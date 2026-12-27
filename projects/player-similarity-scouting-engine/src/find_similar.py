"""CLI: find players with a similar per-90 profile.

Examples:
    python src/find_similar.py "Haaland" --top 10
    python src/find_similar.py "B.Fernandes" --top 5 --max-price 7.5
    python src/find_similar.py "Gabriel" --all-positions --json

Works offline from players_features.csv (run src/build.py to refresh it).
Similarity is cosine similarity on winsorised, StandardScaler-scaled model
features, restricted to the target's position unless --all-positions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from similarity import similar_players  # noqa: E402

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "players_features.csv"
RADAR_LABELS = ["Finishing", "Creation", "Influence", "Bonus",
                "Defensive actions", "Solidity", "Availability", "Output"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("player", help='player name, e.g. "Haaland"')
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--all-positions", action="store_true",
                        help="do not restrict neighbours to the same position")
    parser.add_argument("--max-price", type=float, default=None,
                        help="only neighbours at or below this FPL price (£m)")
    parser.add_argument("--min-minutes", type=int, default=None,
                        help="only neighbours with at least this many minutes")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    if not args.csv.exists():
        print(f"{args.csv} not found — run `python src/build.py` first.", file=sys.stderr)
        return 1
    df = pd.read_csv(args.csv)
    try:
        target, neighbours = similar_players(
            df, args.player, top=args.top,
            same_position=not args.all_positions,
            max_price=args.max_price, min_minutes=args.min_minutes)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({
            "target": {k: (target[k].item() if hasattr(target[k], "item") else target[k])
                       for k in ["name", "team", "position", "price", "minutes",
                                 "total_points", "points_per90", "archetype"]},
            "neighbours": neighbours[["name", "team", "position", "price", "minutes",
                                      "similarity", "points_per90", "goals_per90",
                                      "xg_per90", "assists_per90", "xa_per90",
                                      "archetype"]].round(4).to_dict("records"),
        }, indent=2, ensure_ascii=False, default=str))
        return 0

    print(f"\n{target['name']} ({target['team']}, {target['position']}) — "
          f"£{target['price']:.1f}m, {int(target['minutes'])} mins, "
          f"{int(target['total_points'])} pts ({target['points_per90']:.2f}/90)")
    print(f"Archetype: {target['archetype']}")
    radar = " · ".join(
        f"{label} {target['radar_' + label.lower().replace(' ', '_')]:.0f}"
        for label in RADAR_LABELS)
    print(f"Percentile radar (vs {target['position']}s, 100 = best): {radar}\n")

    scope = "all positions" if args.all_positions else f"{target['position']} only"
    print(f"Most similar ({scope}):")
    header = (f"{'#':<3}{'Player':<22}{'Team':<6}{'Pos':<5}{'Price':<8}{'Mins':<7}{'Sim':<7}"
              f"{'Pts/90':<8}{'G/90':<7}{'xG/90':<7}{'A/90':<7}{'xA/90':<7}Archetype")
    print(header)
    print("-" * len(header))
    for i, n in enumerate(neighbours.itertuples(), 1):
        print(f"{i:<3}{n.name:<22}{n.team:<6}{n.position:<5}£{n.price:<7.1f}{int(n.minutes):<7}"
              f"{n.similarity:<7.3f}{n.points_per90:<8.2f}{n.goals_per90:<7.2f}"
              f"{n.xg_per90:<7.2f}{n.assists_per90:<7.2f}{n.xa_per90:<7.2f}{n.archetype}")
    print("\nSimilarity = profile shape, not quality. Check pts/90, minutes and "
          "price before shortlisting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
