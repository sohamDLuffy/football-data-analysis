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
dashboard.html      Standalone interactive dashboard (no dependencies):
                    alerts, transfer planner, searchable explorer, watchlist
insights.py         Pure alert/transfer/filter/watchlist logic (tested)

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
    try:
        import insights as _insights
        insight_data = {
            "alerts": _insights.alerts_engine(players, limit=60),
            "transfer_targets": _insights.transfer_suggestions(players, limit=8),
        }
    except Exception:  # dashboard must still render if insights is absent
        insight_data = {"alerts": [], "transfer_targets": []}
    payload = json.dumps({"players": embedded, "teams": teams,
                          "boards": boards, "meta": meta,
                          "insights": insight_data})
    # player news/names are external text: stop "</script>" breaking out
    payload = payload.replace("</", "<\\/")
    return DASHBOARD_TEMPLATE.replace("__PAYLOAD__", payload)


DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FPL Player Value &amp; xGI Analysis — Soham Dhuri</title>
<style>
:root{--bg:#0b1020;--card:#141b33;--card2:#1b2547;--ink:#eef1ff;--mut:#9aa6cc;--acc:#37e08b;--acc2:#ffd23f;--bad:#ff7a90;--line:#26305a;--radius:16px}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:radial-gradient(900px 420px at 80% -80px,#1d2a5e 0,var(--bg) 55%);color:var(--ink)}
.wrap{max-width:1180px;margin:0 auto;padding:0 18px 60px}
.skip{position:absolute;left:-999px;top:0;background:var(--acc);color:#06240f;padding:10px 16px;border-radius:0 0 10px 0;font-weight:700;z-index:20}
.skip:focus{left:0}
:focus-visible{outline:3px solid var(--acc2);outline-offset:2px;border-radius:6px}
nav{position:sticky;top:0;z-index:10;display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:12px 0;background:rgba(11,16,32,.92);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
nav .brand{font-weight:800;margin-right:auto}nav a{color:var(--mut);text-decoration:none;padding:7px 12px;border-radius:99px;font-size:14px}
nav a:hover,nav a:focus-visible{color:var(--ink);background:var(--card2)}
header{padding:30px 0 4px}h1{font-size:clamp(26px,4vw,42px);margin:0 0 8px;line-height:1.12}
.sub{color:var(--mut);max-width:860px;line-height:1.6}section{scroll-margin-top:76px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr));gap:14px;margin:22px 0}
.kpi,.card{background:linear-gradient(180deg,#172040,var(--card));border:1px solid var(--line);border-radius:var(--radius);padding:18px;box-shadow:0 10px 28px rgba(0,0,0,.28)}
.kpi b{font-size:24px;display:block;line-height:1.25}.kpi span{color:var(--mut);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(350px,100%),1fr));gap:16px;margin-top:16px}
h2{font-size:20px;margin:26px 0 6px}.card h2,.card h3{margin-top:0}h3{font-size:17px}
.note{color:var(--mut);font-size:13px;margin:0 0 12px;line-height:1.55}
.tbl{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;min-width:340px}
th,td{padding:8px 6px;text-align:right;border-bottom:1px solid var(--line);vertical-align:top}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600;white-space:nowrap}
.pos,.badge{font-size:11px;padding:2px 8px;border-radius:99px;background:#22305e;color:#cfe0ff;white-space:nowrap}
.badge.bad{background:#4a1d2b;color:#ffb3c0}.badge.warn{background:#4a3d14;color:#ffe28a}.badge.good{background:#123d28;color:#8ff0bd}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:end;background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:16px;margin-top:16px}
.controls label{display:flex;flex-direction:column;gap:6px;font-size:13px;color:var(--mut);font-weight:600}
.controls .check{flex-direction:row;align-items:center;color:var(--ink);padding-bottom:9px}
input,select,button{font:inherit;color:var(--ink);background:#0e1530;border:1px solid var(--line);border-radius:10px;padding:9px 11px}
input[type=search]{min-width:min(240px,80vw)}input[type=range]{padding:0;accent-color:var(--acc)}
input[type=checkbox]{width:18px;height:18px;accent-color:var(--acc)}
button{cursor:pointer;background:var(--card2)}button:hover{border-color:var(--acc)}
.btn-primary{background:var(--acc);color:#06240f;font-weight:800;border-color:var(--acc)}
.filters{display:flex;flex-wrap:wrap;gap:6px}.filters button{border-radius:99px;padding:8px 15px}
.filters button[aria-pressed=true]{background:var(--acc);color:#06240f;font-weight:800;border-color:var(--acc)}
.star{background:transparent;border:0;font-size:19px;line-height:1;padding:4px 6px;color:var(--mut)}
.star[aria-pressed=true]{color:var(--acc2)}
.bar{display:flex;align-items:center;gap:10px;margin:8px 0;font-size:14px}.bar .nm{width:130px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar .tr{flex:1;background:#0e1530;border-radius:99px;height:14px}.bar .fl{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--acc),var(--acc2))}
.alert{border-left:4px solid var(--acc);background:#101936;border-radius:10px;padding:12px 14px;margin:10px 0}
.alert.high{border-color:var(--bad)}.alert.medium{border-color:var(--acc2)}
.alert b{display:block;margin-bottom:3px}.alert p{margin:3px 0;color:var(--mut);font-size:13.5px;line-height:1.5}
.alert .act{color:var(--ink);font-weight:600}
.empty{border:1px dashed var(--line);border-radius:12px;padding:18px;color:var(--mut);text-align:center;line-height:1.55}
.error{border:1px solid var(--bad);background:#2b1220;border-radius:12px;padding:16px}
footer{color:var(--mut);font-size:13px;margin-top:32px;line-height:1.6}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
@media(max-width:640px){.bar .nm{width:96px}nav .brand{width:100%}th,td{padding:7px 4px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}*{transition:none!important}}
</style></head><body>
<a class="skip" href="#main">Skip to main content</a>
<div class="wrap">
<nav aria-label="Dashboard sections">
 <span class="brand">⚽ FPL Player Value</span>
 <a href="#overview">Overview</a><a href="#alerts">Alerts</a><a href="#transfers">Transfers</a>
 <a href="#explorer">Explorer</a><a href="#teams">Teams</a>
</nav>
<main id="main">
<header id="overview">
<h1>FPL Player Value &amp; Expected-Goal Involvement</h1>
<p class="sub" id="meta">Loading player data…</p>
<p class="sub"><strong>Method:</strong> official FPL API snapshot. Value = total points ÷ price (£m).
xGI/90 = (expected goals + expected assists) per 90 minutes. Leaderboards require 450+ minutes
(~5 full matches) so small samples don't distort rankings. Differentials = under 10% ownership.
Alerts and transfer scores are transparent rules (see <code>insights.py</code>) — signals, not guarantees.</p>
</header>
<noscript><p class="error">This dashboard needs JavaScript for its tables, alerts and filters. The underlying data is in <code>players_clean.csv</code> and <code>summary.json</code>.</p></noscript>
<div id="app-error" class="error" hidden role="alert"></div>
<div class="kpis" id="kpis" aria-label="Headline findings"></div>

<section id="alerts" aria-labelledby="alerts-h">
<h2 id="alerts-h">🚨 Proactive alerts</h2>
<p class="note">Form surges/slumps, elite value, differentials, underlying xGI and injury/status flags —
ranked by severity. Fixture alerts appear only when fixture-difficulty data is present.</p>
<div class="card">
 <label for="alert-kind" class="note" style="display:block">Show
  <select id="alert-kind">
   <option value="ALL">All alert types</option><option value="status">Injury / status</option>
   <option value="form_surge">Form surges</option><option value="form_slump">Form slumps</option>
   <option value="value">Elite value</option><option value="differential">Differentials</option>
   <option value="underlying">Underlying xGI</option>
   <option value="fixture_easy">Easy fixtures</option><option value="fixture_hard">Hard fixtures</option>
   <option value="fixture_blank">Blank gameweeks</option>
  </select></label>
 <div id="alert-list" aria-live="polite"><p class="empty">Loading alerts…</p></div>
</div>
</section>

<section id="transfers" aria-labelledby="transfers-h">
<h2 id="transfers-h">🔁 Transfer planner</h2>
<p class="note">Pick a player you own and your bank: same-position replacements that improve the
transparent buy score (form/£m, pts/£m, xGI/90 or pts/90, differential and fixture bonuses;
unavailable players are never suggested). Leave “I own” empty for the best buys overall.</p>
<div class="controls">
 <label>I own (optional)<select id="own-select"><option value="">— best buys overall —</option></select></label>
 <label>Bank (£m)<input id="bank" type="number" min="0" max="50" step="0.1" value="0"></label>
 <button id="transfer-btn" class="btn-primary" type="button">Suggest transfers</button>
</div>
<div class="card" style="margin-top:16px"><div id="transfer-list" aria-live="polite"><p class="empty">Loading suggestions…</p></div></div>
</section>

<section id="explorer" aria-labelledby="explorer-h">
<h2 id="explorer-h">🔎 Player explorer &amp; watchlist</h2>
<p class="note">Search, filter and sort every 450+ minute player. Tap ☆ to watch a player —
your watchlist is saved in this browser (<code>localStorage</code>) and survives reloads.</p>
<div class="controls" role="search">
 <label>Search player or team<input id="q" type="search" placeholder="e.g. Haaland, Arsenal…" autocomplete="off"></label>
 <div><span class="note" id="pos-label">Position</span>
  <div class="filters" id="filters" role="group" aria-labelledby="pos-label"></div></div>
 <label>Sort by<select id="sort">
  <option value="buy_score">Buy score</option><option value="points_per_million">Points per £m</option>
  <option value="form_per_million">Form per £m</option><option value="form">Form</option>
  <option value="xgi_per_90">xGI / 90</option><option value="total_points">Total points</option>
  <option value="price_m">Price (low first)</option><option value="ownership_pct">Ownership (low first)</option>
 </select></label>
 <label>Max price <output id="price-out" for="max-price">£16.0m</output>
  <input id="max-price" type="range" min="3.5" max="16" step="0.1" value="16"></label>
 <label>Max ownership<select id="max-own">
  <option value="">Any</option><option value="5">Under 5%</option>
  <option value="10">Under 10% (differential)</option><option value="25">Under 25%</option></select></label>
 <label class="check"><input id="avail-only" type="checkbox"> Available only</label>
 <label class="check"><input id="watch-only" type="checkbox"> Watchlist only</label>
 <button id="reset" type="button">Reset filters</button>
</div>
<p class="note" id="result-count" aria-live="polite" style="margin-top:12px"></p>
<div class="card"><div class="tbl" id="explorer-table"><p class="empty">Loading players…</p></div></div>
<div class="card" style="margin-top:16px">
 <h3>⭐ Your watchlist</h3><div id="watchlist" aria-live="polite"></div>
 <button id="watch-clear" type="button">Clear watchlist</button>
</div>
</section>

<h2>Leaderboards</h2>
<div class="grid">
 <section class="card"><h3>💰 Best value — points per £m</h3><p class="note">Most FPL points returned for every £1m spent.</p><div class="tbl" id="t-value"></div></section>
 <section class="card"><h3>🎯 xGI per 90 leaders (MID/FWD)</h3><p class="note">Highest quality + volume of chances involved in, per 90 minutes.</p><div id="bars"></div></section>
 <section class="card"><h3>📈 Price vs total points</h3><p class="note">Each dot is a player (450+ mins). Top-left = cheap and productive. Colour = position.</p><div id="scatter"></div></section>
 <section class="card"><h3>🔥 Form value — form per £m</h3><p class="note">Recent form (FPL's form metric) relative to price.</p><div class="tbl" id="t-form"></div></section>
 <section class="card"><h3>💎 Differentials — low ownership, high xGI/90</h3><p class="note">Under 10% owned attackers with elite underlying numbers.</p><div class="tbl" id="t-diff"></div></section>
 <section class="card" id="teams"><h3>🏟️ Team attack &amp; defence summary</h3><p class="note">Attack = summed player xGI. Defence = xGC/90 proxy from regular GK/DEF (lower is better).</p><div class="tbl" id="t-teams"></div></section>
</div>
<footer id="foot"></footer>
</main></div>
<script>
"use strict";
const D=__PAYLOAD__, M=D.meta||{}, PLAYERS=D.players||[];
const fmt=(n,d=2)=>Number(n||0).toFixed(d);
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const $=id=>document.getElementById(id);
const UNAVAILABLE=new Set(["i","s","u","n"]);
const STATUS={a:["Available","good"],d:["Doubtful","warn"],i:["Injured","bad"],s:["Suspended","bad"],u:["Unavailable","bad"],n:["Not in squad","bad"]};
/* --- buy score: mirror of insights.buy_score (keep thresholds in sync) --- */
function fixtureInfo(p){
  const avg=Number(p.avg_fdr_next5??p.avg_fdr??p.fdr_next);
  if(Number.isFinite(avg)&&avg>=1&&avg<=5)return{avg,blanks:0};
  if(typeof p.fixtures==="string"&&p.fixtures){
    const fdrs=[...p.fixtures.matchAll(/FDR\s*([1-5])/gi)].map(m=>+m[1]);
    const blanks=(p.fixtures.match(/\bBLANK\b/gi)||[]).length;
    if(fdrs.length||blanks)return{avg:fdrs.length?fdrs.reduce((a,b)=>a+b,0)/fdrs.length:null,blanks};
  }return null;
}
function buyScore(p){
  const st=String(p.status||"a").toLowerCase();
  if(UNAVAILABLE.has(st))return 0;
  let s=Math.min((p.form_per_million||0)*25,35)+Math.min((p.points_per_million||0)*1.2,24)
       +Math.min((p.form||0)*1.5,12);
  s+=["MID","FWD"].includes(p.position)?Math.min((p.xgi_per_90||0)*30,25)
                                       :Math.min((p.points_per_90||0)*3,18);
  if((p.ownership_pct??100)<10)s+=6*(1-(p.ownership_pct||0)/10);
  const fx=fixtureInfo(p);
  if(fx&&fx.avg!=null)s+=(3-fx.avg)*4-6*fx.blanks;
  if((p.minutes||0)<450)s*=p.minutes>0?0.55+0.45*(p.minutes/450):0.55;
  if(st==="d")s*=0.5;
  return Math.round(Math.max(s,0)*100)/100;
}
function reasons(p){
  const r=[`buy score ${fmt(buyScore(p),1)}`,`form ${fmt(p.form,1)} (${fmt(p.form_per_million)} /£m)`,
           `${fmt(p.points_per_million,1)} pts/£m`];
  if(["MID","FWD"].includes(p.position))r.push(`${fmt(p.xgi_per_90)} xGI/90`);
  if((p.ownership_pct??100)<10)r.push(`differential at ${fmt(p.ownership_pct,1)}% ownership`);
  const fx=fixtureInfo(p); if(fx&&fx.avg!=null)r.push(`avg FDR ${fmt(fx.avg,1)} upcoming`);
  if(String(p.status||"a").toLowerCase()==="d")r.push("CAUTION: doubtful — check team news");
  return r;
}
/* --- watchlist (localStorage, graceful fallback) --- */
const WKEY="fpl-value-watchlist-v1"; let watch=[];
try{watch=JSON.parse(localStorage.getItem(WKEY)||"[]").filter(id=>PLAYERS.some(p=>p.player_id===id));}catch(e){watch=[];}
function saveWatch(){try{localStorage.setItem(WKEY,JSON.stringify(watch));}catch(e){/* private mode: keep in memory */}}
function toggleWatch(id){watch=watch.includes(id)?watch.filter(x=>x!==id):[...watch,id];saveWatch();renderExplorer();renderWatchlist();}
/* --- alerts (embedded from insights.alerts_engine; JS fallback recompute) --- */
function alertsFor(p){
  const out=[],st=String(p.status||"a").toLowerCase(),atk=["MID","FWD"].includes(p.position);
  const add=(kind,sev,score,head,reason,action)=>out.push({player_id:p.player_id,name:p.name,kind,severity:sev,score,headline:head,reason,action});
  if(UNAVAILABLE.has(st)||st==="d")add("status",UNAVAILABLE.has(st)?"high":"medium",
    UNAVAILABLE.has(st)?60+Math.min(p.ownership_pct||0,25):45+Math.min(p.ownership_pct||0,20),
    `${p.name} is ${(STATUS[st]||[st])[0].toLowerCase()}`,p.news||`FPL status flag '${st}'.`,
    UNAVAILABLE.has(st)?"Avoid / plan a transfer out":"Check team news before the deadline; have bench cover ready");
  if(UNAVAILABLE.has(st)||(p.minutes||0)<450)return out;
  if(p.form>=6)add("form_surge","medium",50+p.form*4,`${p.name} is in form (${fmt(p.form,1)})`,
    `Form ${fmt(p.form,1)} at £${fmt(p.price_m,1)}m (${fmt(p.form_per_million)} form/£m).`,"Strong transfer-in candidate while the run lasts");
  else if(p.form<=2&&p.total_points>=40)add("form_slump","low",45-p.form*5,`${p.name} has gone cold (form ${fmt(p.form,1)})`,
    `Only ${fmt(p.form,1)} form despite ${p.total_points} season points.`,"Consider selling before value/points stall further");
  if(p.points_per_million>=15)add("value","medium",40+p.points_per_million,
    `${p.name} is elite value (${fmt(p.points_per_million,1)} pts/£m)`,`${p.total_points} points for £${fmt(p.price_m,1)}m.`,
    "Budget enabler: frees funds for premiums elsewhere");
  if(atk&&p.ownership_pct<10&&p.xgi_per_90>=0.45)add("differential","medium",45+p.xgi_per_90*40,
    `Differential: ${p.name} (${fmt(p.ownership_pct,1)}% owned)`,`${fmt(p.xgi_per_90)} xGI/90 at only ${fmt(p.ownership_pct,1)}% ownership.`,
    "Rank-climbing pick if minutes look secure");
  if(atk&&p.xgi_per_90>=0.65)add("underlying","low",35+p.xgi_per_90*40,`${p.name} has elite underlying numbers`,
    `${fmt(p.xgi_per_90)} xGI/90 over ${p.minutes} minutes.`,"Hold / buy: process is stronger than a hot streak");
  const fx=fixtureInfo(p);
  if(fx&&fx.blanks)add("fixture_blank","high",80,`${p.name} has ${fx.blanks} blank gameweek(s)`,
    "No fixture in part of the upcoming run.","Bench, transfer out, or plan a chip around the blank");
  else if(fx&&fx.avg!=null&&fx.avg<=2.4)add("fixture_easy","medium",55+(3-fx.avg)*15,
    `Kind fixtures for ${p.name} (avg FDR ${fmt(fx.avg,1)})`,"Upcoming opponents are rated among the easiest (FPL FDR).","Good window to buy / captain");
  else if(fx&&fx.avg!=null&&fx.avg>=3.8)add("fixture_hard","medium",50+(fx.avg-3)*15,
    `Tough fixtures for ${p.name} (avg FDR ${fmt(fx.avg,1)})`,"Upcoming opponents are rated among the hardest (FPL FDR).","Delay buying / consider selling before the run");
  return out;
}
const SEV={high:3,medium:2,low:1};
const ALL_ALERTS=(D.insights&&D.insights.alerts&&D.insights.alerts.length?D.insights.alerts
  :PLAYERS.flatMap(alertsFor).sort((a,b)=>b.score-a.score||SEV[b.severity]-SEV[a.severity]));
function renderAlerts(){
  const kind=$("alert-kind").value;
  const list=ALL_ALERTS.filter(a=>kind==="ALL"||a.kind===kind).slice(0,12);
  $("alert-list").innerHTML=list.length?list.map(a=>
    `<article class="alert ${esc(a.severity)}"><b>${esc(a.headline)}
     <span class="badge ${a.severity==="high"?"bad":a.severity==="medium"?"warn":"good"}">${esc(a.severity)}</span></b>
     <p>${esc(a.reason)}</p><p class="act">→ ${esc(a.action)}</p></article>`).join("")
    :`<p class="empty">No alerts of this type in the current snapshot. Try “All alert types”, or re-run the script for fresh data.</p>`;
}
/* --- transfer planner (mirror of insights.transfer_suggestions) --- */
function renderTransfers(){
  const ownId=$("own-select").value,bank=Math.max(0,Number($("bank").value)||0);
  const pool=PLAYERS.filter(p=>!UNAVAILABLE.has(String(p.status||"a").toLowerCase()));
  let html="";
  if(!ownId){
    const top=[...pool].sort((a,b)=>buyScore(b)-buyScore(a)).slice(0,8);
    html=top.map((p,i)=>`<article class="alert"><b>#${i+1} Buy ${esc(p.name)} <span class="pos">${esc(p.position)}</span>
      £${fmt(p.price_m,1)}m · ${esc(p.team)}</b><p>${esc(reasons(p).join(" · "))}</p></article>`).join("");
  }else{
    const out=PLAYERS.find(p=>String(p.player_id)===ownId);
    if(!out){$("transfer-list").innerHTML=`<p class="empty">That player is not in the current data. Pick another.</p>`;return;}
    const cands=pool.filter(p=>p.position===out.position&&p.player_id!==out.player_id
      &&p.price_m<=out.price_m+bank+1e-9&&buyScore(p)>buyScore(out))
      .sort((a,b)=>buyScore(b)-buyScore(a)).slice(0,6);
    html=cands.length?cands.map(p=>{const d=p.price_m-out.price_m;return `<article class="alert">
      <b>${esc(out.name)} → ${esc(p.name)} <span class="pos">${esc(p.position)}</span>
      (${d>=0?"+":"−"}£${fmt(Math.abs(d),1)}m, score +${fmt(buyScore(p)-buyScore(out),1)})</b>
      <p>${esc(reasons(p).join(" · "))} · replaces ${esc(out.name)} (buy score ${fmt(buyScore(out),1)}, form ${fmt(out.form,1)})</p></article>`;}).join("")
      :`<p class="empty">No same-position upgrade for ${esc(out.name)} within £${fmt(out.price_m+bank,1)}m improves the buy score.
        Try a bigger bank, or hold — ${esc(out.name)} already scores ${fmt(buyScore(out),1)}.</p>`;
  }
  $("transfer-list").innerHTML=html||`<p class="empty">No suggestions available in this snapshot.</p>`;
}
/* --- explorer --- */
let pos="ALL";const POS=["ALL","GKP","DEF","MID","FWD"],COL={GKP:"#ffd23f",DEF:"#4da3ff",MID:"#37e08b",FWD:"#ff6b9d"};
function filtered(){
  const q=$("q").value.trim().toLowerCase(),maxP=Number($("max-price").value),
        maxO=$("max-own").value?Number($("max-own").value):null,sort=$("sort").value;
  const asc=sort==="price_m"||sort==="ownership_pct";
  const val=p=>sort==="buy_score"?buyScore(p):Number(p[sort]||0);
  return PLAYERS.filter(p=>(pos==="ALL"||p.position===pos)
    &&(!q||`${p.name} ${p.full_name||""} ${p.team}`.toLowerCase().includes(q))
    &&p.price_m<=maxP+1e-9&&(maxO===null||p.ownership_pct<=maxO+1e-9)
    &&(!$("avail-only").checked||String(p.status||"a").toLowerCase()==="a")
    &&(!$("watch-only").checked||watch.includes(p.player_id)))
    .sort((a,b)=>(asc?val(a)-val(b):val(b)-val(a))||String(a.name).localeCompare(String(b.name)));
}
function starBtn(p){const on=watch.includes(p.player_id);
  return `<button type="button" class="star" data-watch="${esc(p.player_id)}" aria-pressed="${on}"
   aria-label="${on?"Remove":"Add"} ${esc(p.name)} ${on?"from":"to"} watchlist" title="Watchlist">${on?"★":"☆"}</button>`;}
function renderExplorer(){
  const list=filtered(),shown=list.slice(0,25);
  $("result-count").textContent=list.length
    ?`Showing ${shown.length} of ${list.length} player${list.length===1?"":"s"} matching your filters.`
    :"No players match your filters.";
  $("explorer-table").innerHTML=shown.length?`<table><thead><tr><th scope="col">Player</th><th scope="col">£m</th>
    <th scope="col">Pts</th><th scope="col">Pts/£m</th><th scope="col">Form</th><th scope="col">xGI/90</th>
    <th scope="col">Own%</th><th scope="col">Buy score</th><th scope="col">Status</th><th scope="col"><span class="sr">Watchlist</span></th></tr></thead>
    <tbody>${shown.map(p=>{const st=STATUS[String(p.status||"a").toLowerCase()]||["?","warn"];return `<tr>
     <td>${esc(p.name)} <span class="pos">${esc(p.position)}</span><br><small style="color:var(--mut)">${esc(p.team)}</small></td>
     <td>${fmt(p.price_m,1)}</td><td>${esc(p.total_points)}</td><td>${fmt(p.points_per_million,1)}</td>
     <td>${fmt(p.form,1)}</td><td>${fmt(p.xgi_per_90)}</td><td>${fmt(p.ownership_pct,1)}</td>
     <td><strong>${fmt(buyScore(p),1)}</strong></td><td><span class="badge ${st[1]}">${st[0]}</span></td>
     <td>${starBtn(p)}</td></tr>`;}).join("")}</tbody></table>`
    :`<p class="empty">No players match. Loosen the price/ownership caps, clear the search, or press “Reset filters”.</p>`;
  document.querySelectorAll("[data-watch]").forEach(b=>b.onclick=()=>toggleWatch(
    PLAYERS.find(p=>String(p.player_id)===b.dataset.watch)?.player_id));
}
function renderWatchlist(){
  const list=PLAYERS.filter(p=>watch.includes(p.player_id))
    .sort((a,b)=>buyScore(b)-buyScore(a));
  $("watchlist").innerHTML=list.length?list.map(p=>{const a=alertsFor(p)[0];return `<article class="alert">
    <b>${esc(p.name)} <span class="pos">${esc(p.position)}</span> £${fmt(p.price_m,1)}m · buy score ${fmt(buyScore(p),1)}</b>
    <p>${a?esc(a.headline)+" — "+esc(a.action):"No active alerts; form "+fmt(p.form,1)+", "+fmt(p.points_per_million,1)+" pts/£m."}</p></article>`;}).join("")
    :`<p class="empty">Your watchlist is empty. Tap ☆ next to any player in the explorer to track them here.</p>`;
  $("watch-clear").disabled=!list.length;
}
/* --- leaderboards / charts (position-filtered) --- */
function rows(list,cols){return list.length?'<table><thead><tr><th scope="col">Player</th>'+cols.map(c=>`<th scope="col">${c[0]}</th>`).join("")+"</tr></thead><tbody>"+
  list.map(p=>`<tr><td>${esc(p.name)} <span class="pos">${esc(p.position)}</span><br><small style="color:var(--mut)">${esc(p.team)}</small></td>`+
  cols.map(c=>`<td>${c[1](p)}</td>`).join("")+"</tr>").join("")+"</tbody></table>"
  :`<p class="empty">No players in this position filter.</p>`;}
function renderBoards(){
  const pool=PLAYERS.filter(p=>pos==="ALL"||p.position===pos);
  const by=(k,n=10,src=pool)=>[...src].sort((a,b)=>b[k]-a[k]).slice(0,n);
  $("t-value").innerHTML=rows(by("points_per_million"),[["£m",p=>fmt(p.price_m,1)],["Pts",p=>esc(p.total_points)],["Pts/£m",p=>fmt(p.points_per_million,1)]]);
  const xg=by("xgi_per_90",10,pool.filter(p=>["MID","FWD"].includes(p.position)));
  const mx=Math.max(...xg.map(p=>p.xgi_per_90),0.01);
  $("bars").innerHTML=xg.length?xg.map(p=>
   `<div class="bar"><span class="nm">${esc(p.name)}</span><span class="tr"><span class="fl" style="width:${p.xgi_per_90/mx*100}%"></span></span><b>${fmt(p.xgi_per_90)}</b></div>`).join("")
   :'<p class="empty">No MID/FWD in this filter — pick ALL, MID or FWD.</p>';
  $("t-form").innerHTML=rows(by("form_per_million"),[["£m",p=>fmt(p.price_m,1)],["Form",p=>fmt(p.form,1)],["Form/£m",p=>fmt(p.form_per_million)]]);
  const diff=by("xgi_per_90",10,pool.filter(p=>["MID","FWD"].includes(p.position)&&p.ownership_pct<10));
  $("t-diff").innerHTML=diff.length?rows(diff,[["Own%",p=>fmt(p.ownership_pct,1)],["xGI/90",p=>fmt(p.xgi_per_90)],["£m",p=>fmt(p.price_m,1)]])
   :'<p class="empty">No differentials in this filter.</p>';
  if(!pool.length){$("scatter").innerHTML='<p class="empty">No players to plot in this filter.</p>';return;}
  const W=520,H=320,pad=42,xs=pool.map(p=>p.price_m),ys=pool.map(p=>p.total_points);
  const x0=Math.min(...xs)-0.3,x1=Math.max(...xs)+0.3,y1=Math.max(...ys)*1.08||1;
  const X=v=>pad+(v-x0)/((x1-x0)||1)*(W-pad-12),Y=v=>H-pad-(v/y1)*(H-pad-14);
  $("scatter").innerHTML=
   `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Scatter plot of price versus total points">
    <line x1="${pad}" y1="${H-pad}" x2="${W-12}" y2="${H-pad}" stroke="#26305a"/>
    <line x1="${pad}" y1="10" x2="${pad}" y2="${H-pad}" stroke="#26305a"/>
    <text x="${W/2}" y="${H-8}" fill="#9aa6cc" font-size="12" text-anchor="middle">Price (£m)</text>
    <text x="14" y="${H/2}" fill="#9aa6cc" font-size="12" transform="rotate(-90 14 ${H/2})" text-anchor="middle">Total points</text>
    ${pool.map(p=>`<circle cx="${X(p.price_m)}" cy="${Y(p.total_points)}" r="4" fill="${COL[p.position]||"#9aa6cc"}" opacity="0.85"><title>${esc(p.name)} (${esc(p.team)}) £${fmt(p.price_m,1)}m · ${esc(p.total_points)} pts</title></circle>`).join("")}
    ${by("total_points",3).map(p=>`<text x="${X(p.price_m)+7}" y="${Y(p.total_points)-6}" fill="#eef1ff" font-size="12">${esc(p.name)}</text>`).join("")}
   </svg><p class="note">${POS.slice(1).map(p=>`<span style="color:${COL[p]}">●</span> ${p}`).join(" &nbsp; ")}</p>`;
}
function init(){
  if(!PLAYERS.length)throw new Error("No eligible players in the embedded data. Re-run fpl_player_value_analysis.py to refresh the snapshot.");
  $("meta").textContent=
   `Official FPL API snapshot fetched ${M.fetched_at_ist||"—"} · Current gameweek: ${M.current_gameweek??"—"} · Next: ${M.next_gameweek??"—"} · ${M.player_count??PLAYERS.length} players · ${M.eligible_count??PLAYERS.length} with 450+ minutes.`;
  $("foot").textContent="Source: fantasy.premierleague.com/api/bootstrap-static/ · Built with Python (standard library only) by Soham Dhuri. "+
   "Limitations: xG/xA are model estimates, not certainties; team defence is a proxy (see README); prices/ownership change daily; alerts are rules, not predictions.";
  const topPts=[...PLAYERS].sort((a,b)=>b.total_points-a.total_points)[0];
  const topVal=[...PLAYERS].sort((a,b)=>b.points_per_million-a.points_per_million)[0];
  const atk=PLAYERS.filter(p=>["MID","FWD"].includes(p.position));
  const topXgi=[...atk].sort((a,b)=>b.xgi_per_90-a.xgi_per_90)[0];
  const topBuy=[...PLAYERS].sort((a,b)=>buyScore(b)-buyScore(a))[0];
  $("kpis").innerHTML=[
   [`${topPts.name} · ${topPts.total_points}`,`Most total points (${topPts.team}, £${fmt(topPts.price_m,1)}m)`],
   [`${topVal.name} · ${fmt(topVal.points_per_million,1)}`,`Best value, points per £m (£${fmt(topVal.price_m,1)}m)`],
   [topXgi?`${topXgi.name} · ${fmt(topXgi.xgi_per_90)}`:"—","Best xGI per 90 (MID/FWD)"],
   [`${topBuy.name} · ${fmt(buyScore(topBuy),1)}`,`Top buy score right now (${topBuy.team}, £${fmt(topBuy.price_m,1)}m)`]]
   .map(x=>`<div class="kpi"><b>${esc(x[0])}</b><span>${esc(x[1])}</span></div>`).join("");
  $("filters").innerHTML=POS.map(p=>`<button type="button" data-p="${p}" aria-pressed="${p==="ALL"}">${p}</button>`).join("");
  document.querySelectorAll("#filters button").forEach(b=>b.onclick=()=>{pos=b.dataset.p;
    document.querySelectorAll("#filters button").forEach(x=>x.setAttribute("aria-pressed",String(x===b)));
    renderBoards();renderExplorer();});
  $("own-select").innerHTML='<option value="">— best buys overall —</option>'+
    [...PLAYERS].sort((a,b)=>String(a.name).localeCompare(String(b.name)))
    .map(p=>`<option value="${esc(p.player_id)}">${esc(p.name)} (${esc(p.position)}, ${esc(p.team)}, £${fmt(p.price_m,1)}m)</option>`).join("");
  const teams=D.teams||[];
  $("t-teams").innerHTML=teams.length?'<table><thead><tr><th scope="col">Team</th><th scope="col">Squad xG</th><th scope="col">Squad xGI</th><th scope="col">xGC/90*</th></tr></thead><tbody>'+
   teams.map(t=>`<tr><td>${esc(t.team)}</td><td>${fmt(t.squad_xg,1)}</td><td>${fmt(t.squad_xgi,1)}</td><td>${t.def_xgc_per_90_proxy==null?"—":fmt(t.def_xgc_per_90_proxy)}</td></tr>`).join("")+"</tbody></table>"
   :'<p class="empty">No team summary in this snapshot.</p>';
  ["q","sort","max-own","avail-only","watch-only"].forEach(id=>$(id).addEventListener("input",renderExplorer));
  $("max-price").addEventListener("input",e=>{$("price-out").textContent=`£${fmt(e.target.value,1)}m`;renderExplorer();});
  $("reset").onclick=()=>{$("q").value="";$("sort").value="buy_score";$("max-price").value=16;
    $("price-out").textContent="£16.0m";$("max-own").value="";$("avail-only").checked=false;$("watch-only").checked=false;
    pos="ALL";document.querySelectorAll("#filters button").forEach(x=>x.setAttribute("aria-pressed",String(x.dataset.p==="ALL")));
    renderBoards();renderExplorer();};
  $("alert-kind").addEventListener("change",renderAlerts);
  $("transfer-btn").onclick=renderTransfers;
  $("own-select").addEventListener("change",renderTransfers);
  $("bank").addEventListener("input",renderTransfers);
  $("watch-clear").onclick=()=>{watch=[];saveWatch();renderExplorer();renderWatchlist();};
  renderAlerts();renderTransfers();renderBoards();renderExplorer();renderWatchlist();
}
try{init();}catch(err){const e=$("app-error");e.hidden=false;
  e.textContent="⚠ "+err.message+" The CSV/JSON outputs in this folder still contain the full data.";}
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
    import insights
    summary = {"meta": meta, "leaderboards": boards, "teams": teams,
               "insights": {
                   "alerts": insights.alerts_engine(players, limit=20),
                   "transfer_targets": insights.transfer_suggestions(players),
               },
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
    top_alerts = summary["insights"]["alerts"]
    if top_alerts:
        print(f"Top alert [{top_alerts[0]['severity']}]: {top_alerts[0]['headline']}")
    print(f"Wrote players_clean.csv, team_summary.csv, summary.json, dashboard.html to {outdir}")


if __name__ == "__main__":
    main()
