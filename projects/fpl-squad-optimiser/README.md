<div align="center">

**SOHAM DHURI · FOOTBALL DATA ANALYSIS**

# FPL Squad Optimiser

### The provably optimal £100m FPL squad, solved with integer programming

![Python](https://img.shields.io/badge/Python-0B1220?style=flat-square&logo=python&logoColor=white) ![PuLP / CBC](https://img.shields.io/badge/PuLP%20/%20CBC-0B1220?style=flat-square) ![data: Official FPL API](https://img.shields.io/badge/data-Official%20FPL%20API-0B1220?style=flat-square&labelColor=1E293B)

[← Portfolio](../../) · [Dashboard](dashboard.html) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>

---

Picks a provably optimal 15-man Fantasy Premier League squad for a
transparent expected-points (xPts) model, using integer linear programming
(PuLP + CBC solver) on **live data from the official FPL API**, and compares
it against a greedy baseline and budget/premium sensitivity scenarios.

**Snapshot in this repo:** data retrieved **2026-12-27 09:50 UTC** from
`fantasy.premierleague.com/api/bootstrap-static/` and `/api/fixtures/`.
Current gameweek **GW17**, optimising for **GW18–GW21** (4-GW horizon;
GW18 deadline 2026-12-29 18:00 UTC). 583 selectable players scored,
358 in the eligible pool (available/doubtful, availability > 0, ≥90 minutes).
Re-running the script re-fetches live data, so results will move with
prices, form and injuries — that is the point.

## Results (2026-12-27 snapshot)

**Optimal squad: 3-4-3, £99.8m of £100.0m, captain Haaland, vice-captain Barnes.**
Objective **271.38 xPts** over GW18–21 (XI 232.86 + captain 28.64 +
0.15 × bench 65.90); XI + captain = **261.49 xPts** over 4 GWs,
**65.63 xPts** in GW18 alone. CBC status: Optimal. All constraints
verified — zero violations (see `metrics.json` / tests).

| Pos | Player | Team | Cost | xPts GW18–21 | Role |
|---|---|---|---|---|---|
| GK | Verbruggen | BHA | £5.0m | 22.25 | XI |
| DEF | De Cuyper | BHA | £5.8m | 23.35 | XI |
| DEF | Hill | BOU | £6.0m | 18.29 | XI |
| DEF | Hall | NEW | £5.2m | 18.13 | XI |
| MID | Barnes | NEW | £6.6m | 24.72 | XI (VC) |
| MID | B.Fernandes | MUN | £11.7m | 20.51 | XI |
| MID | Gomez | BHA | £5.1m | 19.84 | XI |
| MID | Manzambi | AVL | £6.3m | 17.71 | XI |
| FWD | Haaland | MCI | £15.9m | 28.64 | XI (C) |
| FWD | Calvert-Lewin | LEE | £6.5m | 20.25 | XI |
| FWD | N.Jackson | AVL | £7.0m | 19.17 | XI |
| GK | Tzolakis | HUL | £4.7m | 18.43 | Bench 1 |
| DEF | Silva | BOU | £5.3m | 17.54 | Bench 2 |
| DEF | Hume | SUN | £4.2m | 16.86 | Bench 3 |
| MID | Slater | HUL | £4.5m | 13.07 | Bench 4 |

Note the model triple-up on Brighton (Verbruggen, De Cuyper, Gomez) — the
max-3-per-club constraint binds — and still finds room for both Haaland
(£15.9m) and B.Fernandes (£11.7m) by going cheap in defence.

### ILP vs greedy baseline

| Method | Cost | Formation | Captain | Objective xPts | XI+captain (4 GW) | XI+captain (GW18) |
|---|---|---|---|---|---|---|
| **ILP (PuLP/CBC)** | £99.8m | 3-4-3 | Haaland | **271.38** | **261.49** | **65.63** |
| Greedy (xPts/£m + best-swap upgrades) | £99.5m | 3-4-3 | Haaland | 270.19 | 260.22 | 65.11 |

The greedy baseline picks by xPts-per-million respecting every rule, then
repeatedly applies the best improving same-position swap until stuck.
Even so, ILP beats it by **+1.19 objective xPts (+0.44%)** — greedy strands
itself in a local optimum that only a global solver escapes. (A pure
value-greedy with no swap upgrades scored just 245.86 and left £19.8m
unspent, which is why the baseline includes the upgrade pass: it is the
honest, strong baseline.)

### Sensitivity scenarios

| Scenario | Cost | Formation | Captain | Objective xPts | Δ vs base |
|---|---|---|---|---|---|
| Budget £95.0m | £94.7m | 4-3-3 | Haaland | 268.23 | −3.15 |
| **Base £100.0m** | £99.8m | 3-4-3 | Haaland | **271.38** | — |
| Budget £105.0m | £105.0m | 4-3-3 | Haaland | 272.43 | +1.05 |
| No premium (£12.0m+ excluded) | £96.1m | 5-3-2 | Barnes | 257.27 | −14.11 |
| No Haaland | £96.1m | 5-3-2 | Barnes | 257.27 | −14.11 |

Reading: budget has sharply diminishing returns (£95m→£100m buys +3.15 xPts,
£100m→£105m only +1.05), while the premium question dominates everything —
dropping Haaland costs **14.11 objective xPts (−5.2%)** over 4 GWs, mostly
via losing the best captain. "No premium" and "No Haaland" coincide because
Haaland (£15.9m) is currently the *only* player priced £12.0m+; the next
most expensive is B.Fernandes at £11.7m. The no-Haaland squad leaves £3.9m
unspent because, under this xPts model, no legal upgrade improves it —
price and modelled xPts are only loosely coupled (see Limitations).

## Architecture

```
src/
  data.py       Fetch bootstrap-static + fixtures from the official FPL API
                (stdlib urllib; no auth). Determines current/next GW.
  model.py      Transparent xPts model (formula below) -> per-player
                xPts for each GW of the horizon; eligible-pool filter.
  optimiser.py  ILP (PuLP/CBC), greedy baseline, constraint validator.
                Supports lock/ban players, a forced captain and a forced
                formation in both the ILP and the greedy baseline.
  planner.py    Pure planning logic: captain ranking with reasoning,
                chip advice (wildcard / free hit / bench boost / triple
                captain), hand-picked-squad validation, scenario deltas.
  dashboard.py  Renders dashboard.html (standalone: inline CSS/JS/SVG, no
                libraries) — pitch view, bench order, interactive planner
                (lock/ban/captain/formation/budget with live validation and
                a generated re-solve command), chip planner, captain
                ranking, scenario comparison, ILP-vs-greedy table.
  main.py       End-to-end run: fetch -> score -> solve -> scenarios ->
                optimal_squad.csv, players_scored.csv, metrics.json,
                dashboard.html.
tests/
  test_constraints.py  Validates committed CSV/metrics legality and
                agreement, plus synthetic ILP/greedy/validator tests.
  test_edge_cases.py   xPts model blanks/doubles, availability, NaN safety.
  test_planner.py      Lock/ban/captain/formation, chip thresholds, captain
                ranking, user-squad validation, scenario comparison,
                dashboard feature checks. (32 tests total.)
```

Outputs: `optimal_squad.csv` (the 15, with role/bench order/captaincy),
`players_scored.csv` (all 583 players with model inputs and xPts — audit
the model yourself), `metrics.json` (meta, optimal vs greedy, scenarios,
constraint-validation results, and a `planner` block: constraints used,
captain ranking, chip advice, scenario comparison), `dashboard.html`
(open in any browser).

## Methodology

### Expected-points model (`src/model.py`)

Every input is a published official-API field; the only coefficients are
the ones written here.

```
component_rate = 2.0                                    (60+ min appearance)
               + xG/90 × goal_points[pos]               (GK/DEF 6, MID 5, FWD 4)
               + xA/90 × 3                              (assist)
               + clean_sheets/90 × cs_points[pos]       (GK/DEF 4, MID 1, FWD 0)
               + saves/90 ÷ 3                           (GK only)

base_rate = 0.50 × form + 0.30 × points_per_game + 0.20 × component_rate
```

- **Small-sample shrinkage:** `base_rate` is blended toward the positional
  median (players with ≥450 minutes) with weight `minutes/(minutes+270)`,
  so a 90-minute cameo cannot top the rankings on form alone.
- **Minutes reliability:** factor `0.5 + 0.5 × minutes/max_minutes_in_league`.
- **Availability:** `chance_of_playing_next_round/100` for the next GW
  (status fallback if null: available 1.0, doubtful 0.75, else 0),
  recovering halfway to 1.0 in later horizon GWs.
- **Fixture difficulty:** per fixture, `1 + (3 − FDR) × 0.06`
  (FDR 2 → ×1.06, FDR 5 → ×0.88), ×1.02 home / ×0.99 away. Blank GW = 0,
  double GW sums both fixtures.
- `xPts(GW) = base_rate_shrunk × minutes_factor × availability_factor ×
  fixture_factor`; `xpts_horizon` sums GW18–21.

### Integer program (`src/optimiser.py`)

Binary variables per player: `s` (in 15-man squad), `x` (in starting XI),
`c` (captain).

```
maximise  Σ x·xPts  +  Σ c·xPts  +  0.15 · Σ (s − x)·xPts
          └─ XI ──┘   └ captain ┘   └──── bench cover ────┘
subject to
  Σs = 15;  GK 2 / DEF 5 / MID 5 / FWD 3
  Σ cost·s ≤ budget (£100.0m base)
  ≤ 3 players per club
  Σx = 11;  x ≤ s;  formation GK 1, DEF 3–5, MID 2–5, FWD 1–3
  Σc = 1;   c ≤ x
```

The 0.15 bench weight values auto-sub cover without letting bench strength
cannibalise the XI. Bench order in the output is reserve GK first, then
outfield bench by descending xPts. CBC solves this to proven optimality
in seconds (358-player pool → ~1,074 binary variables).

## Design & UX

The [standalone dashboard](dashboard.html) presents the optimal XI on a pitch
view in the portfolio's dark premium language: deep-navy surface (`#0F172A`),
slate cards (`#1E293B`), a restrained green pitch gradient, and off-white
text. Typography is the native system stack (`-apple-system, "Segoe UI",
Roboto`) for instant offline rendering. The layout leads with the decision —
formation, captain, budget — then the evidence: ILP-versus-greedy comparison,
sensitivity scenarios and constraint validation, in one file with inline
CSS/JS/SVG and no server.

**Interactive planner** (static page, solver stays in Python):

- **Lock / ban / captain / formation / budget** — toggle 🔒/🚫 on any squad
  or top-80 pool player (searchable), force a captain or formation, change
  the budget. Validation mirrors `src/planner.py` live (position quotas,
  ≤3 per club, locked cost vs budget, banned-captain and formation checks)
  with named violations, and the panel generates the exact
  `python -m src.main --lock … --ban … --captain …` command to copy and
  re-solve to proven optimality.
- **Chip planner** — set free transfers, bank and which chips remain;
  wildcard / free-hit / bench-boost / triple-captain verdicts (play /
  consider / hold / unavailable, scored 0–100) update with their reasons:
  unavailable/blanking XI players vs free transfers, bench xPts next GW
  (≥16 play, ≥12 consider), captain ceiling (≥8 play, ≥6.5 consider).
- **Captain ranking** — XI ranked by next-GW xPts discounted by
  availability, with reasoning; #1 captain, #2 vice-captain.
- **Scenario comparison** — pick any two scenarios for objective/cost
  deltas and xPts per extra £m, alongside the bar chart and table.

**UX/accessibility:** sticky section nav with skip link, semantic
headings/landmarks, labelled controls, `aria-pressed` lock/ban toggles,
`aria-live` validation/advice regions, visible focus rings, empty states,
loading placeholders, an error banner if embedded data is missing,
scrolling tables on small screens, responsive pitch/cards and
`prefers-reduced-motion` support. All player names are escaped.

```mermaid
flowchart LR
    A[FPL API + fixtures] --> B[Expected-points model]
    B --> C[Integer program — PuLP/CBC]
    C --> D[Optimal 15 + captain]
    B --> E[Greedy baseline]
    D --> F[Comparison + sensitivity]
    E --> F
    F --> G[dashboard.html]
```

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # pulp==2.9.0 (bundles CBC solver)
python -m src.main                   # live fetch + solve + all outputs
python -m src.main --budget 95 --horizon 6
python -m src.main --lock Haaland --ban "B.Fernandes" --captain Haaland \
    --formation 3-5-2 --free-transfers 2 --bank 1.5   # planner constraints
python -m unittest discover -s tests -v   # 32 tests
open dashboard.html
```

`requirements.txt` pins `pulp==2.9.0`: PuLP 4.x dropped the bundled CBC
binary, so 2.9.0 is the version that runs out of the box. Everything else
is Python standard library.

## Limitations

- **xPts is a model, not a forecast guarantee.** Form and points-per-game
  are backward-looking and already contain some of what xGI/90 measures;
  the 0.50/0.30/0.20 blend is a judgement call, exposed here so it can be
  argued with. Bonus points, defensive-contribution points, penalties won,
  and set-piece roles are not modelled explicitly.
- **Captain held across the horizon.** The objective credits the same
  captain's double points in all 4 GWs; in reality you'd re-captain weekly,
  which slightly understates squads with two elite captaincy options. (The
  planner's captain ranking is next-GW based, for the weekly decision.)
- **Chips are advised, transfers are not planned.** The chip planner and
  captain ranking reason from the solved squad, but this remains a one-shot
  wildcard-style pick at today's prices: no selling prices, hits, price
  changes, team value or multi-week transfer sequencing, and no
  ownership/differential strategy. Chip thresholds are stated rules of
  thumb, not simulation.
- **Availability is coarse.** `chance_of_playing` is a single percentage;
  doubtful players are discounted, not scenario-modelled, and late team
  news after the run is not reflected. Re-run close to the deadline.
- **Fixture difficulty uses FPL's FDR**, a coarse 1–5 rating, with a linear
  ±6%-per-step adjustment; no opponent-specific attacking/defensive splits.
- **Pool filter** (≥90 minutes, available/doubtful) excludes new signings
  and returning long-term injuries who might be value picks.
- Optimality is **with respect to this xPts model only** — CBC proves no
  legal squad scores higher *under the model*, not that this squad will
  outscore alternatives in reality.

---

<div align="center">

Part of the **Soham Dhuri** portfolio · [All projects](../../) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>
