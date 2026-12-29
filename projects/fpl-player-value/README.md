<div align="center">

**SOHAM DHURI · FOOTBALL DATA ANALYSIS**

# FPL Player Value & Expected-Goal Involvement Analysis

### Best value for money, and whose underlying xGI says the returns are real

![Python](https://img.shields.io/badge/Python-0B1220?style=flat-square&logo=python&logoColor=white) ![data: Official FPL API](https://img.shields.io/badge/data-Official%20FPL%20API-0B1220?style=flat-square&labelColor=1E293B) ![Zero dependencies](https://img.shields.io/badge/Zero%20dependencies-0B1220?style=flat-square)

[← Portfolio](../../) · [Dashboard](dashboard.html) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>

---

By **Soham Dhuri** · Python · Official FPL API · Interactive HTML dashboard

## The question

Which Premier League players offer the best Fantasy Premier League (FPL) value
for money, and whose underlying expected-goal involvement (xGI) suggests their
returns are sustainable — including low-ownership "differential" picks that
most managers are missing?

## Data source

- **Official Fantasy Premier League API** (public, no key required):
  `https://fantasy.premierleague.com/api/bootstrap-static/`
- **Snapshot fetched:** 27 Dec 2026, 14:38 IST
- **Season context from the data itself:** Gameweek 17 current, Gameweek 18
  next, Gameweek 16 last finished · 11,486,794 managers in the game
- **Coverage:** 689 players across 20 clubs; **293 players** meet the
  450+ minutes threshold used for all leaderboards (≈5 full matches, so
  small samples don't distort rankings). Median price among those 293: £5.2m.

> Prices, ownership and form change daily — re-running the script refreshes
> every number, CSV and the dashboard from the live API.

## Metrics defined

| Metric | Definition | Why it matters |
|---|---|---|
| **Points per £m** | Total FPL points ÷ price in £m | Headline value: return on every £1m of budget |
| **xGI per 90** | (Expected goals + expected assists) per 90 minutes | Quality + volume of chances a player is involved in, minute-adjusted |
| **Points per 90** | Total points per 90 minutes | Output rate regardless of minutes played |
| **Form per £m** | FPL's recent-form metric ÷ price | Short-term value: who is hot *and* cheap right now |
| **Differential** | Attacker (MID/FWD) owned by <10% of managers, ranked by xGI/90 | Underlying numbers the crowd hasn't priced in |
| **Team xGC/90 proxy** | Minutes-weighted average expected goals conceded per 90 of a club's regular GK/DEF (450+ mins) | Defensive chance quality conceded (proxy — see Limitations) |

## Key findings (27 Dec 2026 snapshot, GW17)

1. **Best value in the game is a defender.** Brighton's **De Cuyper** (£5.8m)
   returned **115 points = 19.83 points per £m** (1,394 mins, 2 goals, 7 assists,
   xGI 7.81) — the highest value of any player with 450+ minutes. His teammate
   goalkeeper **Verbruggen** (£5.0m, 97 pts, 19.40 pts/£m) is second, and
   Hull City's **Tzolakis** (£4.7m, 88 pts, 18.72 pts/£m) third. Four of the
   top five value players are goalkeepers or defenders — clean-sheet points
   at low prices beat premium attackers on pure value.
2. **Haaland is elite output, poor "value" — and that's fine.** **Haaland**
   (Man City, £15.9m) leads total points (**126**, 16 goals, xG 13.43) and his
   **0.871 xGI/90** is third-best among attackers, but at 7.92 pts/£m he ranks
   only **160th of 293** eligible players on value. The analysis makes the
   trade-off explicit: you pay for ceiling and captaincy, not efficiency.
   Price and points correlate only moderately across eligible players
   (r = 0.40) — expensive does not automatically mean productive.
3. **xGI/90 leaders need a minutes caveat.** **Mateta** (Crystal Palace, £6.3m)
   tops xGI/90 at **0.917** and **Hinshelwood** (Brighton, £5.8m) is second at
   **0.902** — but on just 489 and 505 minutes respectively, barely above the
   450-minute floor. Haaland's 0.871 over 1,519 minutes is the most reliable
   elite rate. Always read rate stats with the sample size.
4. **The differential list is where the edge is.** Mateta (2.2% owned),
   Hinshelwood (0.6%), **Foden** (Man City, £6.7m, 0.791 xGI/90, 1.4% owned)
   and **Saka** (Arsenal, £9.4m, 0.729 xGI/90, 4.5% owned) all post elite
   underlying numbers at low ownership — mostly because limited minutes have
   kept managers away. If their minutes rise, their prices will follow.
5. **Form value favours budget defenders.** Sunderland's **O'Nien** (£3.9m,
   form 5.5, 1.41 form/£m) and **Hume** (£4.2m, form 5.8, 1.38 form/£m) top
   the form-value table; the best attacking form value is **Barnes**
   (Newcastle, £6.6m, 100 pts, form 8.2).
6. **Brighton are the story of the snapshot.** Brighton players fill the top
   of the points, value and form tables, the club's summed squad xG (**35.23**)
   is the league's highest, and their best clean-sheet count is **12**.
   Man City lead summed squad xGI (**58.05**), ahead of Brighton (55.18) and
   Liverpool (53.95). By the defensive proxy, **Spurs (1.079 xGC/90)** and
   **Arsenal (1.096)** concede the lowest-quality chances; Man Utd (1.902)
   and Ipswich Town (1.969) concede the highest.

## Deliverables

| File | What it is |
|---|---|
| `dashboard.html` | Standalone interactive dashboard (single file, no dependencies): sticky section nav, KPI cards, proactive alerts feed, transfer planner, searchable/sortable/filterable player explorer with a persistent watchlist, value/form/differential leaderboards, xGI/90 bars, price-vs-points scatter, team summary |
| `insights.py` | Pure, tested logic behind the proactive features: alerts engine, buy score, transfer suggestions with reasoning, search/filter/sort, watchlist state (mirrored in the dashboard JS) |
| `fpl_player_value_analysis.py` | Reproducible Python pipeline (standard library only): fetch → clean → derive metrics → insights → export CSVs/JSON → render dashboard |
| `players_clean.csv` | 689 players × 28 columns: price, points, minutes, goals/assists, xG/xA/xGI, per-90s, value, form, ownership, status/news |
| `team_summary.csv` | 20 clubs: summed squad xG/xGI, player goals/assists, defensive xGC/90 proxy, best clean sheets |
| `summary.json` | Headline leaderboards, top-20 alerts, transfer targets + snapshot metadata used by the dashboard |

## Design & UX

The [standalone dashboard](dashboard.html) sets the portfolio's dark premium
language: deep-navy surface (`#0B1020`), indigo-slate cards (`#141B33`),
off-white text (`#EEF1FF`) with muted blue-grey (`#9AA6CC`) secondary labels,
emerald (`#37E08B`) as the primary accent and gold (`#FFD23F`) reserved for
standouts. Typography is the native system stack, so it renders instantly
offline.

**Proactive features** (rules in `insights.py`, mirrored in dashboard JS):

- **Alerts engine** — form surges/slumps, elite value, low-ownership
  differentials, elite underlying xGI and injury/status flags, ranked by a
  score that weights severity and ownership (an injured 40%-owned regular
  outranks an injured fringe player). Unavailable players only ever get a
  status alert, never a buy pitch. Fixture-difficulty alerts (easy/hard run,
  blank gameweeks) fire **only when fixture data is present** on a player
  record — the bootstrap snapshot has none, so none are invented.
- **Transfer planner** — pick a player you own plus your bank and get
  same-position replacements that improve a transparent **buy score**
  (form/£m, pts/£m, xGI/90 for attackers / pts/90 for defenders, differential
  and fixture bonuses; doubtful halved, unavailable excluded), each with its
  reasoning. With no owned player picked it lists the best buys overall.
- **Player explorer** — search by player/team, position buttons, sort
  (buy score, value, form, xGI/90, price, ownership…), max-price slider,
  max-ownership cap, available-only and watchlist-only toggles, reset, and a
  live result count.
- **Watchlist** — star any player; the list persists in `localStorage`,
  shows each watched player's current top alert, and can be cleared.

**UX/accessibility:** sticky section navigation with a skip link, semantic
headings/landmarks, labelled controls, `aria-pressed` toggles, `aria-live`
result/alert regions, visible focus rings, empty states with recovery hints
for every panel, a loading placeholder and an error banner if embedded data
is missing, horizontally scrolling tables on small screens, responsive
grids, and `prefers-reduced-motion` support. Player names/news are escaped
before rendering.

```mermaid
flowchart LR
    A[FPL API snapshot] --> B[Clean + 450-min threshold]
    B --> C[Value + xGI/90 metrics]
    C --> D[Leaderboards + differentials]
    D --> E[CSVs + dashboard.html]
```

## How to run

```bash
python3 fpl_player_value_analysis.py            # refresh everything from the live API
python3 fpl_player_value_analysis.py --outdir . # or choose an output folder
python3 -m pytest tests -q                     # 29 tests (pip install pytest)
```

No installs needed — Python 3.9+ standard library only. Then open
`dashboard.html` in any browser: check **Alerts** first, use the
**Transfer planner** for a player you own, and star players in the
**Explorer** to build a watchlist. The insights logic is also importable:

```python
import insights
insights.alerts_engine(players)                       # ranked alert feed
insights.transfer_suggestions(players, owned_ids=[411], bank_m=1.5)
insights.filter_players(players, query="arsenal", max_price_m=6.0)
```

## Limitations (honest ones)

- **xG/xA are model estimates**, not certainties; different providers model
  chances differently. Treat xGI as a signal, not a guarantee.
- **Team defence is a proxy.** The bootstrap endpoint has no team-level
  xGA table, so xGC/90 is estimated from regular defenders' on-pitch xGC.
  Summed squad xG similarly approximates team xG.
- **Snapshot, not a forecast.** Injury/status alerts use the API's
  status/news fields, and fixture alerts activate only if fixture-difficulty
  data is added to the player records — the bootstrap endpoint alone has
  none, so there is no fixture, injury-return or rotation modelling yet.
  Alerts and buy scores are transparent rules, not predictions.
- **Rate stats near the 450-minute floor are noisy** (see finding 3).
- FPL points reward fantasy-specific actions (bonus, clean sheets), so
  "value" here is FPL value — a related but distinct question from real-world
  player quality.

## Next steps for this project

1. Feed next-5 fixture difficulty (FDR) from the fixtures endpoint into the
   player records so the already-built fixture alerts and buy-score fixture
   bonus activate on live data.
2. Track snapshots weekly to measure price/ownership movement vs underlying
   numbers (are differentials being bought before they haul?).
3. Extend to a Power BI version of the dashboard for BI-tool portfolio proof.
4. Apply the same pipeline to Indian football data (ISL) as public data allows.

## Portfolio / LinkedIn blurb (ready to post)

> ⚽ Built my first football data analysis project.
>
> Using Python and the official Fantasy Premier League API (689 players,
> Gameweek 17 snapshot), I analysed which Premier League players offer the
> best value for money and whose expected-goal involvement (xGI per 90)
> suggests sustainable returns.
>
> Headline findings: the best value in the game is a £5.8m defender
> (19.83 points per £m); Haaland leads total points but ranks 160th on pure
> value; and several sub-5%-owned attackers are posting elite underlying
> numbers most managers haven't noticed yet.
>
> The project includes a reproducible Python pipeline (fetch → clean →
> metrics → CSVs), an interactive dashboard, and an honest write-up of
> methodology and limitations. This is step one in my move toward a career
> in football data analysis — feedback welcome!
>
> #FootballAnalytics #SportsData #Python #DataAnalysis #FPL #PremierLeague

*Honest framing: this is a self-built portfolio project using public data —
not professional club experience. The blurb says exactly that.*

---

<div align="center">

Part of the **Soham Dhuri** portfolio · [All projects](../../) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>
