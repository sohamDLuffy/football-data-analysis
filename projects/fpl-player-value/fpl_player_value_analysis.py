#!/usr/bin/env python3
"""
Premier League / FPL Player Value & Expected-Goal-Involvement Analysis
======================================================================
Author: Soham Dhuri (portfolio project #1 — football data analysis)

Question
--------
Which Premier League players offer the best Fantasy Premier League (FPL)
value for money, and whose underlying expected-goal involvement (xGI)
suggests their returns are sustainable — including low-ownership
"differential" picks?

Data source
-----------
Official Fantasy Premier League API (public, no key required):
    https://fantasy.premierleague.com/api/bootstrap-static/
Fields used: elements (players), teams, element_types (positions),
events (gameweeks).

Outputs (written next to this script, or to --outdir)
-----------------------------------------------------
players_clean.csv   One row per player with cleaned + derived metrics
team_summary.csv    One row per club: attacking output + defensive proxy
summary.json        Headline findings used by the dashboard / README
dashboard.html      Standalone interactive dashboard (no dependencies)

Only the Python standard library is used, so anyone can reproduce this:
    python3 fpl_player_value_analysis.py
"""

import argparse
import csv
import json
import statistics
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

API_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
MIN_MINUTES = 450          # ~5 full matches: minimum sample for leaderboards
DIFFERENTIAL_MAX_OWNERSHIP = 10.0  # % selected-by threshold for differentials


# --------------------------------------------------------------------------
# 1. Fetch
# --------------------------------------------------------------------------
def fetch_bootstrap(url: str = API_URL) -> dict:
    """Download the FPL bootstrap-static payload as parsed JSON."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


# --------------------------------------------------------------------------
# 2. Clean + derive player metrics
# --------------------------------------------------------------------------
def build_players(data: dict) -> list[dict]:
    """Join players to team/position names and compute derived metrics.

    Derived metrics
    ---------------
    price_m            Price in £m (API stores tenths: 159 -> £15.9m)
    points_per_million Total points / price — headline "value" measure
    points_per_90      Total points normalised per 90 minutes
    xgi_per_90         (xG + xA) per 90 — quality of chances involved in
    form_per_million   Recent form (API) per £m — short-term value
    """
    teams = {t["id"]: t["name"] for t in data["teams"]}
    positions = {p["id"]: p["singular_name_short"] for p in data["element_types"]}

    players = []
    for e in data["elements"]:
        minutes = e["minutes"] or 0
        price_m = e["now_cost"] / 10.0
        xg = float(e["expected_goals"] or 0)
        xa = float(e["expected_assists"] or 0)
        xgi = float(e["expected_goal_involvements"] or 0)
        per90 = (lambda v: round(v * 90 / minutes, 3)) if minutes else (lambda v: 0.0)

        players.append({
            "player_id": e["id"],
            "name": e["web_name"],
            "full_name": f"{e['first_name']} {e['second_name']}".strip(),
            "team": teams.get(e["team"], "Unknown"),
            "position": positions.get(e["element_type"], "?"),
            "price_m": price_m,
            "total_points": e["total_points"],
            "minutes": minutes,
            "starts": e["starts"],
            "goals": e["goals_scored"],
            "assists": e["assists"],
            "xg": xg,
            "xa": xa,
            "xgi": xgi,
            "xgi_per_90": per90(xgi),
            "xg_per_90": per90(xg),
            "xa_per_90": per90(xa),
            "points_per_90": per90(e["total_points"]),
            "points_per_million": round(e["total_points"] / price_m, 2) if price_m else 0.0,
            "form": float(e["form"] or 0),
            "form_per_million": round(float(e["form"] or 0) / price_m, 3) if price_m else 0.0,
            "ownership_pct": float(e["selected_by_percent"] or 0),
            "clean_sheets": e["clean_sheets"],
            "goals_conceded": e["goals_conceded"],
            "xgc": float(e["expected_goals_conceded"] or 0),
            "bonus": e["bonus"],
            "status": e["status"],
            "news": e["news"] or "",
        })
    return players


# --------------------------------------------------------------------------
# 3. Team summary
# --------------------------------------------------------------------------
def build_team_summary(players: list[dict]) -> list[dict]:
    """Aggregate player output to club level.

    Attack: summed player xG approximates team xG; summed xGI shows total
    chance involvement. Defence: minutes-weighted average xGC per 90 of a
    club's goalkeepers/defenders (450+ mins) — a proxy for the quality of
    chances the team concedes while its regular defenders are on the pitch.
    It is labelled a proxy because the bootstrap endpoint has no direct
    team-level xG/xGA table.
    """
    rows = []
    for team in sorted({p["team"] for p in players}):
        squad = [p for p in players if p["team"] == team]
        regular_defenders = [
            p for p in squad
            if p["position"] in ("GKP", "DEF") and p["minutes"] >= MIN_MINUTES
        ]
        def_minutes = sum(p["minutes"] for p in regular_defenders)
        # NOTE: each defender's xGC is the team total while he was on the
        # pitch, so a minutes-weighted mean of (xGC per 90) is the proxy:
        xgc_per_90 = (
            round(sum((p["xgc"] * 90 / p["minutes"]) * p["minutes"]
                      for p in regular_defenders) / def_minutes, 3)
            if def_minutes else None
        )
        rows.append({
            "team": team,
            "squad_xg": round(sum(p["xg"] for p in squad), 2),
            "squad_xgi": round(sum(p["xgi"] for p in squad), 2),
            "goals_scored_players": sum(p["goals"] for p in squad),
            "assists_players": sum(p["assists"] for p in squad),
            "top_scorer_points": max(p["total_points"] for p in squad),
            "def_xgc_per_90_proxy": xgc_per_90,
            "best_clean_sheets": max((p["clean_sheets"] for p in squad), default=0),
        })
    return sorted(rows, key=lambda r: -r["squad_xgi"])


# --------------------------------------------------------------------------
# 4. Leaderboards / headline findings
# --------------------------------------------------------------------------
def leaderboards(players: list[dict]) -> dict:
    """Compute the ranked lists shown in the dashboard and README."""
    eligible = [p for p in players if p["minutes"] >= MIN_MINUTES]
    attackers = [p for p in eligible if p["position"] in ("MID", "FWD")]

    def top(rows, key, n=10):
        return sorted(rows, key=lambda p: -p[key])[:n]

    return {
        "best_value": top(eligible, "points_per_million"),
        "xgi_per_90": top(attackers, "xgi_per_90"),
        "form_value": top(eligible, "form_per_million"),
        "differentials": top(
            [p for p in attackers if p["ownership_pct"] < DIFFERENTIAL_MAX_OWNERSHIP],
            "xgi_per_90"),
        "most_points": top(eligible, "total_points", 5),
    }


def gameweek_context(data: dict) -> dict:
    """Identify current / next gameweek from the events table."""
    current = next((e for e in data["events"] if e["is_current"]), None)
    nxt = next((e for e in data["events"] if e["is_next"]), None)
    finished = [e["id"] for e in data["events"] if e["finished"]]
    return {
        "current_gameweek": current["id"] if current else None,
        "next_gameweek": nxt["id"] if nxt else None,
        "last_finished_gameweek": max(finished) if finished else None,
        "total_players_in_game": data.get("total_players"),
    }


# --------------------------------------------------------------------------
# 5. Write CSV / JSON outputs
# --------------------------------------------------------------------------
def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# 6. Dashboard (standalone HTML, inline CSS/JS, SVG charts, no dependencies)
# --------------------------------------------------------------------------
def render_dashboard(players, teams, boards, meta) -> str:
    """Build a single-file dashboard with the computed data embedded."""
    # Embed eligible players (450+ mins) so position filters work offline.
    embedded = [p for p in players if p["minutes"] >= MIN_MINUTES]
    payload = json.dumps({"players": embedded, "teams": teams,
                          "boards": boards, "meta": meta})
    # player news/names are external text: stop "</script>" breaking out
    payload = payload.replace("</", "<\\/")
    return DASHBOARD_TEMPLATE.replace("__PAYLOAD__", payload)


DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FPL Player Value &amp; xGI Analysis — Soham Dhuri</title>
<style>
:root{--bg:#0b1020;--card:#141b33;--ink:#eef1ff;--mut:#9aa6cc;--acc:#37e08b;--acc2:#ffd23f;--line:#26305a}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
.wrap{max-width:1180px;margin:0 auto;padding:28px 18px 60px}
h1{font-size:clamp(26px,4vw,42px);margin:0 0 6px}.sub{color:var(--mut);max-width:820px;line-height:1.55}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin:22px 0}
.kpi,.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px}
.kpi b{font-size:26px;display:block}.kpi span{color:var(--mut);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px;margin-top:16px}
h2{font-size:19px;margin:0 0 4px}.note{color:var(--mut);font-size:13px;margin:0 0 12px;line-height:1.5}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:7px 6px;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600}
.pos{font-size:11px;padding:2px 7px;border-radius:99px;background:#22305e;color:#cfe0ff}
.filters button{background:#1b2547;color:var(--ink);border:1px solid var(--line);border-radius:99px;padding:7px 14px;margin:0 6px 14px 0;cursor:pointer}
.filters button.on{background:var(--acc);color:#06240f;font-weight:700;border-color:var(--acc)}
.bar{display:flex;align-items:center;gap:10px;margin:7px 0;font-size:14px}.bar .nm{width:130px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar .tr{flex:1;background:#0e1530;border-radius:99px;height:14px}.bar .fl{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--acc),var(--acc2))}
footer{color:var(--mut);font-size:13px;margin-top:28px;line-height:1.6}
</style></head><body><div class="wrap">
<h1>⚽ FPL Player Value &amp; Expected-Goal Involvement</h1>
<p class="sub" id="meta"></p>
<p class="sub"><strong>Method:</strong> live official FPL API snapshot. Value = total points ÷ price (£m).
xGI/90 = (expected goals + expected assists) per 90 minutes. Leaderboards require 450+ minutes
(~5 full matches) so small samples don't distort rankings. Differentials = under 10% ownership.</p>
<div class="kpis" id="kpis"></div>
<div class="filters" id="filters"></div>
<div class="grid">
 <section class="card"><h2>💰 Best value — points per £m</h2><p class="note">Most FPL points returned for every £1m spent.</p><div id="t-value"></div></section>
 <section class="card"><h2>🎯 xGI per 90 leaders (MID/FWD)</h2><p class="note">Highest quality + volume of chances involved in, per 90 minutes.</p><div id="bars"></div></section>
 <section class="card"><h2>📈 Price vs total points</h2><p class="note">Each dot is a player (450+ mins). Top-left = cheap and productive. Colour = position.</p><div id="scatter"></div></section>
 <section class="card"><h2>🔥 Form value — form per £m</h2><p class="note">Recent form (FPL's form metric) relative to price.</p><div id="t-form"></div></section>
 <section class="card"><h2>💎 Differentials — low ownership, high xGI/90</h2><p class="note">Under 10% owned attackers with elite underlying numbers.</p><div id="t-diff"></div></section>
 <section class="card"><h2>🏟️ Team attack &amp; defence summary</h2><p class="note">Attack = summed player xGI. Defence = xGC/90 proxy from regular GK/DEF (lower is better).</p><div id="t-teams"></div></section>
</div>
<footer id="foot"></footer></div>
<script>
const D=__PAYLOAD__, M=D.meta;
const fmt=(n,d=2)=>Number(n).toFixed(d);
document.getElementById('meta').textContent=
 `Official FPL API snapshot fetched ${M.fetched_at_ist} · Current gameweek: ${M.current_gameweek} · Next: ${M.next_gameweek} · ${M.player_count} players · ${M.eligible_count} with 450+ minutes.`;
document.getElementById('foot').textContent=
 'Source: fantasy.premierleague.com/api/bootstrap-static/ · Built with Python (standard library only) by Soham Dhuri. '+
 'Limitations: xG/xA are model estimates, not certainties; team defence is a proxy (see README); prices/ownership change daily.';
const topPts=[...D.players].sort((a,b)=>b.total_points-a.total_points)[0];
const topVal=[...D.players].sort((a,b)=>b.points_per_million-a.points_per_million)[0];
const topXgi=[...D.players].filter(p=>['MID','FWD'].includes(p.position)).sort((a,b)=>b.xgi_per_90-a.xgi_per_90)[0];
document.getElementById('kpis').innerHTML=[
 [topPts.name+' · '+topPts.total_points,'Most total points ('+topPts.team+', £'+fmt(topPts.price_m,1)+'m)'],
 [topVal.name+' · '+fmt(topVal.points_per_million,1),'Best value, points per £m (£'+fmt(topVal.price_m,1)+'m)'],
 [topXgi.name+' · '+fmt(topXgi.xgi_per_90),'Best xGI per 90 (MID/FWD)'],
 [M.eligible_count+' / '+M.player_count,'Players with 450+ minutes analysed']]
 .map(x=>`<div class="kpi"><b>${x[0]}</b><span>${x[1]}</span></div>`).join('');
let pos='ALL';
const POS=['ALL','GKP','DEF','MID','FWD'], COL={GKP:'#ffd23f',DEF:'#4da3ff',MID:'#37e08b',FWD:'#ff6b9d'};
document.getElementById('filters').innerHTML=POS.map(p=>`<button data-p="${p}" class="${p=='ALL'?'on':''}">${p}</button>`).join('');
document.querySelectorAll('#filters button').forEach(b=>b.onclick=()=>{pos=b.dataset.p;
 document.querySelectorAll('#filters button').forEach(x=>x.classList.toggle('on',x===b));render();});
function rows(list,cols){return '<table><tr><th>Player</th>'+cols.map(c=>`<th>${c[0]}</th>`).join('')+'</tr>'+
 list.map(p=>`<tr><td>${p.name} <span class="pos">${p.position}</span><br><small style="color:var(--mut)">${p.team}</small></td>`+
 cols.map(c=>`<td>${c[1](p)}</td>`).join('')+'</tr>').join('')+'</table>';}
function render(){
 const pool=D.players.filter(p=>pos=='ALL'||p.position==pos);
 const by=(k,n=10,src=pool)=>[...src].sort((a,b)=>b[k]-a[k]).slice(0,n);
 document.getElementById('t-value').innerHTML=rows(by('points_per_million'),
  [['£m',p=>fmt(p.price_m,1)],['Pts',p=>p.total_points],['Pts/£m',p=>fmt(p.points_per_million,1)]]);
 const xg=by('xgi_per_90',10,pool.filter(p=>['MID','FWD'].includes(p.position)));
 const mx=Math.max(...xg.map(p=>p.xgi_per_90),0.01);
 document.getElementById('bars').innerHTML=xg.map(p=>
  `<div class="bar"><span class="nm">${p.name}</span><span class="tr"><span class="fl" style="display:block;width:${p.xgi_per_90/mx*100}%"></span></span><b>${fmt(p.xgi_per_90)}</b></div>`).join('')
  ||'<p class="note">No MID/FWD in this filter.</p>';
 document.getElementById('t-form').innerHTML=rows(by('form_per_million'),
  [['£m',p=>fmt(p.price_m,1)],['Form',p=>fmt(p.form,1)],['Form/£m',p=>fmt(p.form_per_million,2)]]);
 const diff=by('xgi_per_90',10,pool.filter(p=>['MID','FWD'].includes(p.position)&&p.ownership_pct<10));
 document.getElementById('t-diff').innerHTML=diff.length?rows(diff,
  [['Own%',p=>fmt(p.ownership_pct,1)],['xGI/90',p=>fmt(p.xgi_per_90)],['£m',p=>fmt(p.price_m,1)]])
  :'<p class="note">None in this filter.</p>';
 // Scatter: price (x) vs points (y)
 const W=520,H=320,pad=42,xs=pool.map(p=>p.price_m),ys=pool.map(p=>p.total_points);
 const x0=Math.min(...xs)-0.3,x1=Math.max(...xs)+0.3,y1=Math.max(...ys)*1.08;
 const X=v=>pad+(v-x0)/(x1-x0)*(W-pad-12), Y=v=>H-pad-(v/y1)*(H-pad-14);
 document.getElementById('scatter').innerHTML=
  `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Scatter plot of price versus total points">
   <line x1="${pad}" y1="${H-pad}" x2="${W-12}" y2="${H-pad}" stroke="#26305a"/>
   <line x1="${pad}" y1="10" x2="${pad}" y2="${H-pad}" stroke="#26305a"/>
   <text x="${W/2}" y="${H-8}" fill="#9aa6cc" font-size="12" text-anchor="middle">Price (£m)</text>
   <text x="14" y="${H/2}" fill="#9aa6cc" font-size="12" transform="rotate(-90 14 ${H/2})" text-anchor="middle">Total points</text>
   ${pool.map(p=>`<circle cx="${X(p.price_m)}" cy="${Y(p.total_points)}" r="4" fill="${COL[p.position]}" opacity="0.85"><title>${p.name} (${p.team}) £${fmt(p.price_m,1)}m · ${p.total_points} pts</title></circle>`).join('')}
   ${by('total_points',3).map(p=>`<text x="${X(p.price_m)+7}" y="${Y(p.total_points)-6}" fill="#eef1ff" font-size="12">${p.name}</text>`).join('')}
  </svg><p class="note">${POS.slice(1).map(p=>`<span style="color:${COL[p]}">●</span> ${p}`).join(' &nbsp; ')}</p>`;
}
document.getElementById('t-teams').innerHTML='<table><tr><th>Team</th><th>Squad xG</th><th>Squad xGI</th><th>xGC/90*</th></tr>'+
 D.teams.map(t=>`<tr><td>${t.team}</td><td>${fmt(t.squad_xg,1)}</td><td>${fmt(t.squad_xgi,1)}</td><td>${t.def_xgc_per_90_proxy==null?'—':fmt(t.def_xgc_per_90_proxy)}</td></tr>`).join('')+'</table>';
render();
</script></body></html>
"""


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default=str(Path(__file__).parent),
                        help="Folder for CSV/JSON/HTML outputs")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fetched_at = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %H:%M IST")
    data = fetch_bootstrap()
    players = build_players(data)
    teams = build_team_summary(players)
    boards = leaderboards(players)
    meta = {
        **gameweek_context(data),
        "fetched_at_ist": fetched_at,
        "source": API_URL,
        "player_count": len(players),
        "eligible_count": sum(1 for p in players if p["minutes"] >= MIN_MINUTES),
        "min_minutes": MIN_MINUTES,
    }

    write_csv(sorted(players, key=lambda p: -p["total_points"]),
              outdir / "players_clean.csv")
    write_csv(teams, outdir / "team_summary.csv")

    eligible_prices = [p["price_m"] for p in players
                       if p["minutes"] >= MIN_MINUTES]
    summary = {"meta": meta, "leaderboards": boards, "teams": teams,
               "median_price_eligible": (statistics.median(eligible_prices)
                                         if eligible_prices else None)}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (outdir / "dashboard.html").write_text(
        render_dashboard(players, teams, boards, meta), encoding="utf-8")

    print(f"Fetched {meta['player_count']} players at {fetched_at} "
          f"(current GW {meta['current_gameweek']}, next GW {meta['next_gameweek']})")
    print(f"Eligible (450+ mins): {meta['eligible_count']}")
    for label, key in [("Best value", "best_value"), ("xGI/90", "xgi_per_90"),
                       ("Differential", "differentials")]:
        if not boards[key]:
            print(f"{label}: no eligible players yet")
            continue
        p = boards[key][0]
        print(f"{label}: {p['name']} ({p['team']}, {p['position']}, £{p['price_m']}m) "
              f"pts/£m={p['points_per_million']} xGI/90={p['xgi_per_90']} own={p['ownership_pct']}%")
    print(f"Wrote players_clean.csv, team_summary.csv, summary.json, dashboard.html to {outdir}")


if __name__ == "__main__":
    main()
