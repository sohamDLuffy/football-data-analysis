"""Build a standalone dashboard.html (no external assets, works offline).

Sections: headline KPIs, shot map (SVG pitch, one dot per shot, sized by
out-of-fold xG, goals highlighted, filterable), calibration curve for the
best model on the chronological test set, model comparison table, and
player/team goals-vs-xG tables from out-of-fold predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _table_html(df: pd.DataFrame, columns: list[tuple[str, str]], fmt: dict) -> str:
    head = "".join(f"<th>{label}</th>" for _, label in columns)
    body = ""
    for _, r in df.iterrows():
        cells = ""
        for key, _ in columns:
            v = r[key]
            cells += f"<td>{fmt[key](v) if key in fmt else v}</td>"
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_dashboard(metrics: dict, shots: pd.DataFrame,
                    players: pd.DataFrame, teams: pd.DataFrame) -> str:
    best = metrics["best_model"]
    best_m = metrics["models"][best]
    sb_m = metrics["models"]["StatsBomb xG (benchmark, not a feature)"]
    base_m = metrics["models"]["Baseline (train goal rate)"]
    meta = metrics["dataset"]

    # --- shot map data (compact arrays: x, y, oof_xg, is_goal, player,
    # team, body_part, shot_type, play_pattern -- last three power the
    # shot-explorer filters in dashboard_panel.html / insights.py)
    shot_data = [
        [round(float(r.x), 1), round(float(r.y), 1), round(float(r.oof_xg), 3),
         int(r.is_goal), r.player, r.team, r.body_part, r.shot_type,
         r.play_pattern]
        for r in shots.itertuples()
    ]
    calib = metrics["calibration_test_best_model"]

    model_rows = ""
    for name, m in metrics["models"].items():
        cls = ' class="best"' if name == best else ""
        model_rows += (
            f"<tr{cls}><td>{name}</td><td>{m['roc_auc']:.4f}</td>"
            f"<td>{m['log_loss']:.4f}</td><td>{m['brier']:.4f}</td>"
            f"<td>{m['ece']:.4f}</td><td>{m['non_penalty']['roc_auc']:.4f}</td>"
            f"<td>{m['non_penalty']['log_loss']:.4f}</td></tr>")

    f2 = lambda v: f"{v:.2f}"          # noqa: E731
    f1 = lambda v: f"{v:.1f}"          # noqa: E731
    signed = lambda v: f"{v:+.2f}"     # noqa: E731
    pct = lambda v: f"{v:.1%}"         # noqa: E731
    cols = [("player", "Player"), ("shots", "Shots"), ("goals", "Goals"),
            ("xg", "xG (OOF)"), ("goals_minus_xg", "Goals − xG"),
            ("xg_per_shot", "xG/shot"), ("conversion", "Conversion")]
    fmt = {"xg": f2, "goals_minus_xg": signed, "xg_per_shot": f2, "conversion": pct}
    player_top = _table_html(players.head(10), cols, fmt)
    player_bottom = _table_html(players.tail(10).iloc[::-1], cols, fmt)
    team_cols = [("team", "Team"), ("shots", "Shots"), ("goals", "Goals"),
                 ("xg", "xG (OOF)"), ("goals_minus_xg", "Goals − xG"),
                 ("xg_per_shot", "xG/shot")]
    team_table = _table_html(teams, team_cols,
                             {"xg": f1, "goals_minus_xg": signed, "xg_per_shot": f2})

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xG Shot Quality Model — Premier League 2015/16</title>
<style>
 body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0f172a;color:#e2e8f0}}
 header,main{{max-width:1100px;margin:0 auto;padding:20px}}
 h1{{margin:.2em 0}} h2{{margin-top:36px;border-bottom:2px solid #1e293b;padding-bottom:6px}}
 .sub{{color:#94a3b8}} .kpis{{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}}
 .kpi{{background:#1e293b;border-radius:10px;padding:14px 18px;min-width:150px}}
 .kpi b{{display:block;font-size:1.5em;color:#38bdf8}} .kpi span{{color:#94a3b8;font-size:.85em}}
 table{{border-collapse:collapse;width:100%;margin:10px 0;font-size:.92em}}
 th,td{{padding:7px 10px;border-bottom:1px solid #1e293b;text-align:right}}
 th:first-child,td:first-child{{text-align:left}} th{{color:#94a3b8}}
 tr.best td{{background:#12324a;font-weight:600}}
 button{{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:8px;
   padding:7px 14px;margin-right:8px;cursor:pointer}} button.active{{background:#0369a1}}
 .grid{{display:grid;grid-template-columns:1fr 1fr;gap:24px}} @media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}
 footer{{color:#64748b;font-size:.85em;padding:24px 20px;max-width:1100px;margin:0 auto}}
 svg{{background:#14532d;border-radius:10px;width:100%;height:auto}}
 .cal{{background:#1e293b}} .note{{color:#94a3b8;font-size:.9em}}
</style></head><body>
<header>
 <h1>⚽ xG Shot Quality Model</h1>
 <p class="sub">{meta['competition']} {meta['season']} · {meta['n_shots']:,} shots ·
 {meta['n_goals']} goals · StatsBomb Open Data (fetched {meta['fetch_date_ist']}) ·
 by Soham Dhuri</p>
 <div class="kpis">
  <div class="kpi"><b>{best}</b><span>best model (test log loss)</span></div>
  <div class="kpi"><b>{best_m['roc_auc']:.3f}</b><span>test ROC-AUC</span></div>
  <div class="kpi"><b>{best_m['log_loss']:.3f}</b><span>test log loss (baseline {base_m['log_loss']:.3f})</span></div>
  <div class="kpi"><b>{sb_m['log_loss']:.3f}</b><span>StatsBomb xG log loss, same test shots</span></div>
  <div class="kpi"><b>{meta['n_shots']:,}</b><span>shots, {meta['n_matches']} matches</span></div>
 </div>
 <p class="note">Chronological match-grouped split: train {metrics['split']['train_date_range'][0]}
 → {metrics['split']['train_date_range'][1]} ({metrics['split']['train_matches']} matches),
 test {metrics['split']['test_date_range'][0]} → {metrics['split']['test_date_range'][1]}
 ({metrics['split']['test_matches']} matches). Player/team totals use out-of-fold xG
 (5-fold, grouped by match) so no shot is scored by a model trained on its own match.
 StatsBomb xG is a benchmark only, never a feature.</p>
</header>
<main>
 <h2>Shot map — every shot, sized by xG</h2>
 <p><button type="button" class="fbtn active" data-f="all" aria-pressed="true">All shots</button>
 <button type="button" class="fbtn" data-f="goals" aria-pressed="false">Goals only</button>
 <button type="button" class="fbtn" data-f="nongoals" aria-pressed="false">Non-goals</button></p>
 <svg id="pitch" viewBox="0 0 640 560" role="img" aria-label="Shot map"></svg>
 <p class="note">Attacking half, goal at top ({int((shots['x'] >= 60).sum()):,} of
 {len(shots):,} shots; {int((shots['x'] < 60).sum())} own-half efforts omitted from the map).
 Dot size ∝ out-of-fold xG;
 <span style="color:#facc15">yellow = goal</span>, pale = no goal. Hover a dot for shooter.</p>

 <h2>Calibration — {best}, test set</h2>
 <div class="grid"><div><svg id="calib" class="cal" viewBox="0 0 480 420" role="img" aria-label="Calibration chart: mean predicted xG against observed goal rate"></svg></div>
 <div><p class="note">Shots grouped into 10 equal-count bins by predicted xG.
 Points on the diagonal = perfectly calibrated: when the model says 20%,
 about 20% of those shots become goals. ECE (expected calibration error)
 for {best}: <b>{best_m['ece']:.4f}</b>. Mean predicted xG {best_m['mean_pred_xg']:.3f}
 vs observed goal rate {best_m['observed_goal_rate']:.3f} on the test set.</p></div></div>

 <h2>Model comparison — chronological test set ({metrics['split']['test_shots']:,} shots)</h2>
 <table><thead><tr><th>Model</th><th>ROC-AUC</th><th>Log loss</th><th>Brier</th>
 <th>ECE</th><th>AUC (non-pen)</th><th>Log loss (non-pen)</th></tr></thead>
 <tbody>{model_rows}</tbody></table>
 <p class="note">Lower log loss / Brier / ECE is better; higher AUC is better.
 Non-penalty columns exclude penalties, whose fixed location flatters every model.</p>

 <h2>Players — goals vs xG (min. 50 shots, out-of-fold xG)</h2>
 <h3>Over-performing their chances</h3>{player_top}
 <h3>Under-performing their chances</h3>{player_bottom}
 <p class="note">Goals − xG mixes finishing skill, goalkeeping faced and plain
 variance over one season — it is not a pure finishing-skill ranking.</p>

 <h2>Teams — goals vs xG (out-of-fold xG)</h2>{team_table}
</main>
<footer>Data provided by StatsBomb (Open Data). Model, code and methodology:
 see README.md in this project folder. Portfolio project — not betting advice.</footer>
<script>
const SHOTS={json.dumps(shot_data)};
const CALIB={json.dumps(calib)};
// Pitch: StatsBomb x 60..120 -> svg y (goal top), y 0..80 -> svg x
const pitch=document.getElementById('pitch');
function drawPitch(filter){{
  const sx=y=>40+y/80*560, sy=x=>520-(x-60)/60*480;
  let s=`<rect x="40" y="40" width="560" height="480" fill="none" stroke="#e2e8f0" stroke-width="2"/>
   <rect x="${{sx(18)}}" y="40" width="${{sx(62)-sx(18)}}" height="${{sy(102)-40}}" fill="none" stroke="#e2e8f0"/>
   <rect x="${{sx(30)}}" y="40" width="${{sx(50)-sx(30)}}" height="${{sy(114)-40}}" fill="none" stroke="#e2e8f0"/>
   <rect x="${{sx(36)}}" y="28" width="${{sx(44)-sx(36)}}" height="12" fill="#e2e8f0"/>
   <circle cx="${{sx(40)}}" cy="${{sy(108)}}" r="3" fill="#e2e8f0"/>
   <path d="M ${{sx(30)}} ${{sy(102)}} A 70 70 0 0 0 ${{sx(50)}} ${{sy(102)}}" fill="none" stroke="#e2e8f0"/>`;
  for(const [x,y,xg,goal,player,team] of SHOTS){{
    if(x<60) continue;
    if(filter==='goals'&&!goal) continue;
    if(filter==='nongoals'&&goal) continue;
    const r=2+9*Math.sqrt(xg);
    s+=`<circle cx="${{sx(y).toFixed(1)}}" cy="${{sy(x).toFixed(1)}}" r="${{r.toFixed(1)}}"
      fill="${{goal?'#facc15':'#e2e8f0'}}" fill-opacity="${{goal?0.95:0.35}}"
      stroke="${{goal?'#713f12':'none'}}"><title>${{player}} (${{team}}) — xG ${{xg}}${{goal?', GOAL':''}}</title></circle>`;
  }}
  pitch.innerHTML=s;
}}
drawPitch('all');
document.querySelectorAll('.fbtn').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('.fbtn').forEach(o=>o.classList.remove('active'));
  b.classList.add('active'); document.querySelectorAll('.fbtn').forEach(o=>o.setAttribute('aria-pressed', o===b)); drawPitch(b.dataset.f);
}});
// Calibration chart
const cal=document.getElementById('calib');
const maxV=Math.max(...CALIB.map(d=>Math.max(d.mean_pred,d.observed_rate)))*1.15;
const cx=v=>50+v/maxV*400, cy=v=>380-v/maxV*330;
let c=`<line x1="${{cx(0)}}" y1="${{cy(0)}}" x2="${{cx(maxV)}}" y2="${{cy(maxV)}}" stroke="#64748b" stroke-dasharray="5,5"/>
 <line x1="50" y1="380" x2="450" y2="380" stroke="#94a3b8"/><line x1="50" y1="380" x2="50" y2="50" stroke="#94a3b8"/>
 <text x="250" y="412" fill="#94a3b8" text-anchor="middle" font-size="13">Mean predicted xG (bin)</text>
 <text x="16" y="215" fill="#94a3b8" text-anchor="middle" font-size="13" transform="rotate(-90 16 215)">Observed goal rate</text>`;
c+='<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="'+
   CALIB.map(d=>cx(d.mean_pred)+','+cy(d.observed_rate)).join(' ')+'"/>';
for(const d of CALIB){{
  c+=`<circle cx="${{cx(d.mean_pred)}}" cy="${{cy(d.observed_rate)}}" r="5" fill="#38bdf8">
      <title>pred ${{d.mean_pred.toFixed(3)}}, observed ${{d.observed_rate.toFixed(3)}}, n=${{d.count}}</title></circle>`;
}}
cal.innerHTML=c;
</script></body></html>"""
    panel = (Path(__file__).parent / "dashboard_panel.html").read_text()
    section, _, script = panel.partition("<script>")
    return (html.replace("</main>", section + "</main>")
                .replace("</body>", "<script>" + script + "</body>"))
