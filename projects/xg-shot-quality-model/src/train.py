"""Train and compare xG models with a chronological, match-grouped split.

Split design: matches are ordered by date; the last 20% of matches form the
test set. No match appears in both sets (match-grouped) and the test set is
strictly in the future relative to training (chronological) -- the same
discipline you would need to score next month's shots.

Models: constant baseline, Logistic Regression, Random Forest,
HistGradientBoosting, and XGBoost when installed. StatsBomb's own xG is
scored on the same test set as an external benchmark (never a feature).

For player/team season totals, out-of-fold (OOF) predictions are generated
with 5-fold GroupKFold by match using the best model type, so every shot's
xG comes from a model that never saw its match.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .evaluate import calibration_table, compute_metrics, over_under_table
from .features import (BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES,
                       build_X)

RANDOM_STATE = 42


def chronological_match_split(df: pd.DataFrame, test_match_fraction: float = 0.20):
    """Return (train_df, test_df, info). Split by whole matches, by date."""
    if not 0.0 < test_match_fraction < 1.0:
        raise ValueError("test_match_fraction must be between 0 and 1 (exclusive)")
    match_dates = (df.groupby("match_id")["match_date"].first()
                     .sort_values(kind="mergesort"))
    if len(match_dates) < 2:
        raise ValueError("need at least 2 matches for a train/test split")
    # Clamp so tiny inputs still split: round() gives 0 test matches for
    # <=2 matches, and iloc[-0] would silently select every match as test.
    n_test = min(max(int(round(len(match_dates) * test_match_fraction)), 1),
                 len(match_dates) - 1)
    # Align the boundary to a whole date: every match played on the first
    # test date goes to the test set, so train dates are strictly earlier.
    first_test_date = match_dates.iloc[-n_test]
    test_ids = set(match_dates[match_dates >= first_test_date].index)
    train = df[~df["match_id"].isin(test_ids)].reset_index(drop=True)
    test = df[df["match_id"].isin(test_ids)].reset_index(drop=True)
    if train.empty or test.empty:
        # Whole-date alignment consumed everything (e.g. all matches on one
        # date): there is no chronological split of this data.
        raise ValueError(
            "cannot split chronologically: all matches share the boundary "
            f"date {first_test_date}, leaving an empty train or test set")
    assert not set(train["match_id"]) & set(test["match_id"]), "match leakage"
    assert train["match_date"].max() < test["match_date"].min(), "date leakage"
    info = {
        "train_matches": int(train["match_id"].nunique()),
        "test_matches": int(test["match_id"].nunique()),
        "train_shots": int(len(train)),
        "test_shots": int(len(test)),
        "train_date_range": [str(train["match_date"].min()), str(train["match_date"].max())],
        "test_date_range": [str(test["match_date"].min()), str(test["match_date"].max())],
    }
    return train, test, info


def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC_FEATURES + BINARY_FEATURES),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_FEATURES),
    ])


def make_models() -> dict:
    models = {
        "Baseline (train goal rate)": DummyClassifier(strategy="prior"),
        "Logistic Regression": Pipeline([
            ("prep", _preprocessor(scale_numeric=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000)),
        ]),
        "Random Forest": Pipeline([
            ("prep", _preprocessor(scale_numeric=False)),
            ("clf", RandomForestClassifier(
                n_estimators=500, min_samples_leaf=5, n_jobs=-1,
                random_state=RANDOM_STATE)),
        ]),
        "Hist Gradient Boosting": Pipeline([
            ("prep", _preprocessor(scale_numeric=False)),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                min_samples_leaf=20, l2_regularization=0.1,
                random_state=RANDOM_STATE)),
        ]),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = Pipeline([
            ("prep", _preprocessor(scale_numeric=False)),
            ("clf", XGBClassifier(
                n_estimators=400, learning_rate=0.05, max_depth=4,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                eval_metric="logloss", tree_method="hist",
                random_state=RANDOM_STATE, n_jobs=-1)),
        ])
    except ImportError:
        print("xgboost not installed -- skipping it (pip install xgboost to include)")
    return models


def _feature_importances(model, top_n: int = 15) -> list[dict]:
    """Top coefficients (logistic) or impurity importances (trees)."""
    if not isinstance(model, Pipeline):
        return []
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    if hasattr(clf, "coef_"):
        values = clf.coef_[0]
        kind = "coefficient"
    elif hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
        kind = "importance"
    else:
        return []
    order = np.argsort(np.abs(values))[::-1][:top_n]
    return [{"feature": names[i].split("__", 1)[-1],
             kind: round(float(values[i]), 4)} for i in order]


def train_and_evaluate(df: pd.DataFrame) -> dict:
    train, test, split_info = chronological_match_split(df)
    X_train, y_train = build_X(train), train["is_goal"].values
    X_test, y_test = build_X(test), test["is_goal"].values

    results, fitted, test_preds = {}, {}, {}
    for name, model in make_models().items():
        # DummyClassifier needs no feature engineering; give it raw X anyway.
        model.fit(X_train, y_train)
        pred = model.predict_proba(X_test)[:, 1]
        results[name] = compute_metrics(y_test, pred)
        # Non-penalty slice: penalties (~0.76 xG, fixed location) flatter
        # every model, so report open-play quality separately too.
        mask = test["is_penalty"].values == 0
        results[name]["non_penalty"] = compute_metrics(y_test[mask], pred[mask])
        fitted[name] = model
        test_preds[name] = pred
        print(f"{name:32s} AUC={results[name]['roc_auc']:.4f} "
              f"logloss={results[name]['log_loss']:.4f} "
              f"Brier={results[name]['brier']:.4f} ECE={results[name]['ece']:.4f}")

    # External benchmark: StatsBomb's own xG on the identical test shots.
    results["StatsBomb xG (benchmark, not a feature)"] = compute_metrics(
        y_test, test["statsbomb_xg"].values)
    mask = test["is_penalty"].values == 0
    results["StatsBomb xG (benchmark, not a feature)"]["non_penalty"] = \
        compute_metrics(y_test[mask], test["statsbomb_xg"].values[mask])

    candidates = [n for n in results if not n.startswith(("Baseline", "StatsBomb"))]
    best_name = min(candidates, key=lambda n: results[n]["log_loss"])
    print(f"Best model by test log loss: {best_name}")

    calibration = calibration_table(y_test, test_preds[best_name])

    # Out-of-fold xG for honest full-season player/team totals.
    oof = np.full(len(df), np.nan)
    gkf = GroupKFold(n_splits=5)
    X_all, y_all = build_X(df), df["is_goal"].values
    for fold_train_idx, fold_test_idx in gkf.split(X_all, y_all, groups=df["match_id"]):
        model = make_models()[best_name]
        model.fit(X_all.iloc[fold_train_idx], y_all[fold_train_idx])
        oof[fold_test_idx] = model.predict_proba(X_all.iloc[fold_test_idx])[:, 1]
    assert not np.isnan(oof).any()
    df = df.copy()
    df["oof_xg"] = oof
    oof_metrics = compute_metrics(y_all, oof)
    print(f"OOF ({best_name}, 5-fold match-grouped): AUC={oof_metrics['roc_auc']} "
          f"logloss={oof_metrics['log_loss']} Brier={oof_metrics['brier']}")

    test_out = test.copy()
    test_out["pred_xg"] = test_preds[best_name]
    test_out["best_model"] = best_name

    return {
        "split": split_info,
        "models": results,
        "best_model": best_name,
        "best_model_feature_importances": _feature_importances(fitted[best_name]),
        "logistic_coefficients": _feature_importances(fitted["Logistic Regression"]),
        "calibration_test_best_model": calibration.round(4).to_dict("records"),
        "oof_metrics_best_model": oof_metrics,
        "shots_with_oof": df,
        "test_predictions": test_out,
        "player_table": over_under_table(df, "player", min_shots=50),
        "team_table": over_under_table(df, "team"),
    }
