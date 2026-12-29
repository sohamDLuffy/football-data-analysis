"""Generate dashboard.html: a single standalone file (inline CSS/JS, no
libraries, no external assets) with a pitch view of the optimal XI, an
interactive planner (lock/ban players, force a captain/formation/budget and
get the exact CLI command to re-solve, chip advice, scenario comparison),
the full squad table and the ILP-vs-greedy comparison.

The dashboard is static, so lock/ban/captain choices are validated in the
browser (mirroring ``src/planner.py``) and turned into a ready-to-run
``python -m src.main ...`` command - the solver itself stays in Python.
"""
from __future__ import annotations

import html
import json

from .planner import captain_ranking, chip_planner, compare_scenarios

CSS = """
:root{--bg:#0f172a;--card:#1e293b;--card2:#273549;--ink:#e2e8f0;--mut:#94a3b8;
 --acc:#37e08b;--acc2:#facc15;--bad:#fb7185;--line:#334155;--radius:14px}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
 margin:0;background:radial-gradient(900px 420px at 85% -80px,#1e3a5f 0,var(--bg) 55%);color:var(--ink)}
.wrap{max-width:1080px;margin:0 auto;padding:0 16px 56px}
.skip{position:absolute;left:-999px;top:0;background:var(--acc);color:#06240f;
 padding:10px 16px;border-radius:0 0 10px 0;font-weight:700;z-index:20}
.skip:focus{left:0}:focus-visible{outline:3px solid var(--acc2);outline-offset:2px;border-radius:6px}
nav{position:sticky;top:0;z-index:10;display:flex;flex-wrap:wrap;gap:6px;align-items:center;
 padding:12px 0;background:rgba(15,23,42,.93);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
nav .brand{font-weight:800;margin-right:auto}
nav a{color:var(--mut);text-decoration:none;padding:7px 12px;border-radius:99px;font-size:14px}
nav a:hover,nav a:focus-visible{color:var(--ink);background:var(--card2)}
header{padding:28px 0 4px}h1{font-size:clamp(26px,4vw,38px);margin:0 0 6px}
h2{font-size:20px;margin:30px 0 10px}section{scroll-margin-top:76px}
.sub{color:var(--mut);font-size:14px;line-height:1.6;max-width:880px}
.cards{display:flex;flex-wrap:wrap;gap:12px;margin-top:18px}
.card{background:linear-gradient(180deg,#24344d,var(--card));border:1px solid var(--line);
 border-radius:var(--radius);padding:16px 18px;min-width:min(160px,100%);flex:1;
 box-shadow:0 10px 26px rgba(0,0,0,.26)}
.card .v{font-size:23px;font-weight:750}.card .k{color:var(--mut);font-size:12px;
 text-transform:uppercase;letter-spacing:.05em}
.panel{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:18px}
.pitch{background:linear-gradient(#15803d,#166534);border:2px solid #e2e8f0;
 border-radius:12px;padding:18px 8px;position:relative}
.pitch:before{content:"";position:absolute;left:8px;right:8px;top:50%;
 border-top:2px solid rgba(255,255,255,.5)}
.row{display:flex;flex-wrap:wrap;justify-content:space-evenly;gap:8px;margin:14px 0;position:relative}
.player{background:rgba(15,23,42,.9);border:1px solid #475569;border-radius:8px;
 padding:7px 10px;text-align:center;min-width:104px}
.player .n{font-weight:700;font-size:14px}.player .m{color:#cbd5e1;font-size:12px}
.cap{color:var(--acc2);font-weight:800}
.tbl{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:560px;
 font-size:13.5px;background:var(--card)}
th,td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--mut);text-transform:uppercase;font-size:11px;letter-spacing:.05em;white-space:nowrap}
td.num,th.num{text-align:right}tr.bench{opacity:.78}
.note{color:var(--mut);font-size:13px;line-height:1.6}a{color:#38bdf8}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:end}
.controls label{display:flex;flex-direction:column;gap:6px;font-size:13px;color:var(--mut);font-weight:600}
.controls .check{flex-direction:row;align-items:center;color:var(--ink);padding-bottom:9px}
input,select,button{font:inherit;color:var(--ink);background:#0b1220;
 border:1px solid var(--line);border-radius:10px;padding:9px 11px}
input[type=checkbox]{width:18px;height:18px;accent-color:var(--acc)}
button{cursor:pointer;background:var(--card2)}button:hover{border-color:var(--acc)}
button:disabled{opacity:.5;cursor:not-allowed}
.btn-primary{background:var(--acc);color:#06240f;font-weight:800;border-color:var(--acc)}
.toggle{padding:5px 10px;border-radius:99px;font-size:12.5px;margin:2px}
.toggle[aria-pressed=true].lock{background:var(--acc);color:#06240f;font-weight:800;border-color:var(--acc)}
.toggle[aria-pressed=true].ban{background:var(--bad);color:#2b0a12;font-weight:800;border-color:var(--bad)}
.badge{font-size:11px;padding:2px 8px;border-radius:99px;background:#22305e;color:#cfe0ff;white-space:nowrap}
.badge.bad{background:#4a1d2b;color:#ffb3c0}.badge.warn{background:#4a3d14;color:#ffe28a}
.badge.good{background:#123d28;color:#8ff0bd}
.advice{border-left:4px solid var(--mut);background:#16213a;border-radius:10px;padding:12px 14px;margin:10px 0}
.advice.play{border-color:var(--acc)}.advice.consider{border-color:var(--acc2)}
.advice b{display:block;margin-bottom:3px}.advice p{margin:3px 0;color:var(--mut);font-size:13.5px;line-height:1.55}
.empty{border:1px dashed var(--line);border-radius:12px;padding:18px;color:var(--mut);text-align:center;line-height:1.55}
.error{border:1px solid var(--bad);background:#2b1220;border-radius:12px;padding:16px}
.ok{color:var(--acc);font-weight:700}.viol{color:var(--bad)}
code.cmd{display:block;background:#0b1220;border:1px solid var(--line);border-radius:10px;
 padding:12px;overflow-x:auto;white-space:nowrap;font-size:13px;margin:10px 0}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
@media(max-width:640px){nav .brand{width:100%}.player{min-width:88px}th,td{padding:7px 6px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}*{transition:none!important}}
"""


def _player_chip(p: dict) -> str:
    badge = ' <span class="cap">(C)</span>' if p.get("is_captain") else (
        ' <span class="cap">(VC)</span>' if p.get("is_vice_captain") else "")
    return (f'<div class="player"><div class="n">{html.escape(str(p["name"]))}{badge}</div>'
            f'<div class="m">{html.escape(str(p["team"]))} · {p["position"]} · '
            f'£{p["cost"]:.1f}m</div>'
            f'<div class="m">{p["xpts_horizon"]:.1f} xPts</div></div>')


def _scenario_chart(scenarios: list[dict]) -> str:
    """Inline SVG horizontal bar chart of objective xPts per scenario."""
    if not scenarios:
        return '<p class="empty">No scenarios in this run.</p>'
    vals = [s["objective_xpts"] for s in scenarios]
    lo, hi = min(vals) * 0.92, max(vals) * 1.01
    if hi <= lo:  # all-zero / equal objectives: avoid dividing by zero
        hi = lo + 1.0
    width, row_h, label_w = 980, 34, 300
    bars = []
    for i, s in enumerate(scenarios):
        y = i * row_h + 6
        w = (s["objective_xpts"] - lo) / (hi - lo) * (width - label_w - 90)
        colour = "#38bdf8" if str(s["label"]).startswith("Base") else "#64748b"
        bars.append(
            f'<text x="0" y="{y + 16}" fill="#e2e8f0" font-size="13">'
            f'{html.escape(str(s["label"]))}</text>'
            f'<rect x="{label_w}" y="{y}" width="{w:.0f}" height="20" rx="4" '
            f'fill="{colour}"/>'
            f'<text x="{label_w + w + 8:.0f}" y="{y + 16}" fill="#e2e8f0" '
            f'font-size="13">{s["objective_xpts"]:.1f}</text>')
    height = len(scenarios) * row_h + 12
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
            f'aria-label="Scenario objective xPts chart">{"".join(bars)}</svg>')


def _payload_player(p: dict) -> dict:
    keys = ("id", "name", "team", "position", "role", "bench_order",
            "is_captain", "is_vice_captain", "cost", "xpts_next_gw",
            "xpts_horizon", "form", "xgi_per_90", "minutes", "availability",
            "fixtures")
    out = {k: p.get(k) for k in keys}
    out["key"] = str(p["id"]) if p.get("id") is not None else str(p["name"])
    out.setdefault("availability", 1.0)
    if out["availability"] is None:
        out["availability"] = 1.0
    return out


def render_dashboard(meta: dict, optimal: dict, greedy: dict,
                     scenarios: list[dict], pool: list[dict] | None = None,
                     planner_data: dict | None = None) -> str:
    xi = [p for p in optimal["squad"] if p["role"] == "XI"]
    bench = sorted([p for p in optimal["squad"] if p["role"] == "BENCH"],
                   key=lambda p: p["bench_order"])
    rows_pitch = "".join(
        '<div class="row">' + "".join(_player_chip(p) for p in xi
                                      if p["position"] == pos) + "</div>"
        for pos in ("FWD", "MID", "DEF", "GK"))
    bench_row = ('<div class="row">' + "".join(
        f'<div class="player"><div class="n">{p["bench_order"]}. '
        f'{html.escape(str(p["name"]))}</div><div class="m">'
        f'{html.escape(str(p["team"]))} · {p["position"]} · £{p["cost"]:.1f}m</div>'
        f'<div class="m">{p["xpts_horizon"]:.1f} xPts</div></div>'
        for p in bench) + "</div>")

    if planner_data is None:
        planner_data = {
            "captain_ranking": captain_ranking(optimal["squad"]),
            "chip_advice": chip_planner(
                optimal["squad"],
                bank_m=round(optimal.get("budget", 100.0) - optimal["cost"], 1)),
            "scenario_comparison": compare_scenarios(scenarios),
        }
    pool_top = sorted(pool or optimal["squad"],
                      key=lambda p: -p.get("xpts_horizon", 0))[:80]
    payload = json.dumps({
        "squad": [_payload_player(p) for p in optimal["squad"]],
        "pool": [_payload_player(p) for p in pool_top],
        "scenarios": scenarios,
        "planner": planner_data,
        "budget": optimal.get("budget", 100.0),
        "formation": optimal.get("formation"),
    }).replace("</", "<\\/")

    scen_rows = "".join(
        f'<tr><td>{html.escape(str(s["label"]))}</td>'
        f'<td class="num">£{s["cost"]:.1f}m</td><td>{s["formation"]}</td>'
        f'<td>{html.escape(str(s["captain"]))}</td>'
        f'<td class="num">{s["objective_xpts"]:.2f}</td>'
        f'<td class="num">{s["xi_plus_captain_xpts"]:.2f}</td></tr>'
        for s in scenarios)
    gap = optimal["objective_xpts"] - greedy["objective_xpts"]
    gap_pct = 100 * gap / greedy["objective_xpts"] if greedy["objective_xpts"] else 0
    horizon = meta.get("horizon", 4)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FPL Squad Optimiser — GW{meta['next_gw']}–{meta['horizon_end_gw']}</title>
<style>{CSS}</style></head><body>
<a class="skip" href="#main">Skip to main content</a>
<div class="wrap">
<nav aria-label="Dashboard sections">
 <span class="brand">⚽ FPL Squad Optimiser</span>
 <a href="#squad">Optimal squad</a><a href="#planner">Planner</a>
 <a href="#chips">Chips &amp; captain</a><a href="#scenarios">Scenarios</a>
</nav>
<main id="main">
<header>
<h1>FPL Squad Optimiser</h1>
<p class="sub">Integer programming (PuLP/CBC) on live official FPL API data ·
retrieved {html.escape(str(meta['retrieved_at']))} · current GW{meta['current_gw']},
optimising for GW{meta['next_gw']}–{meta['horizon_end_gw']} ({horizon} GW horizon) ·
xPts = transparent model (form, xGI/90, minutes reliability, fixture difficulty,
availability) — see README. Lock/ban/captain choices below are validated in your
browser and turned into the exact command to re-solve in Python.</p>
</header>
<noscript><p class="error">The pitch, tables and scenarios below work without
JavaScript; the interactive planner needs it. Data is also in
<code>optimal_squad.csv</code> / <code>metrics.json</code>.</p></noscript>
<div id="app-error" class="error" hidden role="alert"></div>

<div class="cards">
<div class="card"><div class="v">£{optimal['cost']:.1f}m</div><div class="k">Squad cost / £{optimal['budget']:.1f}m</div></div>
<div class="card"><div class="v">{optimal['formation']}</div><div class="k">Formation</div></div>
<div class="card"><div class="v">{html.escape(str(optimal['captain']))}</div><div class="k">Captain (VC {html.escape(str(optimal['vice_captain']))})</div></div>
<div class="card"><div class="v">{optimal['xi_plus_captain_xpts']:.1f}</div><div class="k">XI + captain xPts ({horizon} GW)</div></div>
<div class="card"><div class="v">{optimal['xi_plus_captain_xpts_next_gw']:.1f}</div><div class="k">XI + captain xPts (GW{meta['next_gw']})</div></div>
<div class="card"><div class="v">+{gap:.1f} ({gap_pct:.1f}%)</div><div class="k">Objective vs greedy baseline</div></div>
</div>

<section id="squad" aria-labelledby="squad-h">
<h2 id="squad-h">Optimal XI — {optimal['formation']}</h2>
<div class="pitch">{rows_pitch}</div>
<h2>Bench (auto-sub order)</h2>
<div class="pitch">{bench_row}</div>
<h2>Squad detail</h2>
<div class="panel"><div class="tbl" id="squad-table"><p class="empty">Loading squad…</p></div></div>
</section>

<section id="planner" aria-labelledby="planner-h">
<h2 id="planner-h">🧭 Planner — lock, ban, captain, formation, budget</h2>
<p class="note">Lock players who must be in the 15, ban players who must not,
force a captain/formation/budget. Validation (quotas, ≤3 per club, budget,
formation bounds) runs instantly; then copy the generated command to re-solve
to proven optimality. Search the top-80 pool by xPts to lock/ban players
outside the current squad.</p>
<div class="panel">
 <div class="controls">
  <label>Budget (£m)<input id="budget" type="number" min="60" max="120" step="0.5"
    value="{optimal.get('budget', 100.0):.1f}"></label>
  <label>Formation<select id="formation">
   <option value="">Any legal formation</option>
   <option>3-4-3</option><option>3-5-2</option><option>4-3-3</option>
   <option>4-4-2</option><option>4-5-1</option><option>5-3-2</option>
   <option>5-4-1</option></select></label>
  <label>Force captain<select id="captain"><option value="">Solver's choice</option></select></label>
  <label>Search pool<input id="pool-q" type="search" placeholder="e.g. Haaland, MCI…" autocomplete="off"></label>
  <button id="clear-plan" type="button">Clear locks/bans</button>
 </div>
 <p class="note" id="plan-summary" aria-live="polite" style="margin-top:14px"></p>
 <div id="plan-errors" aria-live="polite"></div>
 <label for="cmd" class="note">Re-solve command (copy &amp; run from the project root)</label>
 <code class="cmd" id="cmd">python -m src.main</code>
 <button id="copy-cmd" class="btn-primary" type="button">Copy command</button>
 <span class="note" id="copy-note" aria-live="polite"></span>
 <h3 style="margin-top:22px">Player pool (top 80 by horizon xPts)</h3>
 <div class="tbl" id="pool-table"><p class="empty">Loading pool…</p></div>
</div>
</section>

<section id="chips" aria-labelledby="chips-h">
<h2 id="chips-h">🃏 Chip planner &amp; captain ranking</h2>
<p class="note">Transparent rules from <code>src/planner.py</code>: bench-boost
strength from bench xPts, triple-captain from captain ceiling, wildcard/free-hit
from unavailable/blanking XI players vs your free transfers. Adjust your
situation and the advice updates.</p>
<div class="panel">
 <div class="controls">
  <label>Free transfers<input id="ft" type="number" min="0" max="5" step="1" value="1"></label>
  <label>Bank (£m)<input id="bank" type="number" min="0" max="50" step="0.1"
    value="{max(optimal.get('budget', 100.0) - optimal['cost'], 0):.1f}"></label>
  <span class="note" id="chips-label">Chips available</span>
  <span role="group" aria-labelledby="chips-label">
   <label class="check" style="display:inline-flex;gap:6px;margin-right:10px">
    <input type="checkbox" class="chip-avail" value="wildcard" checked> Wildcard</label>
   <label class="check" style="display:inline-flex;gap:6px;margin-right:10px">
    <input type="checkbox" class="chip-avail" value="free_hit" checked> Free Hit</label>
   <label class="check" style="display:inline-flex;gap:6px;margin-right:10px">
    <input type="checkbox" class="chip-avail" value="bench_boost" checked> Bench Boost</label>
   <label class="check" style="display:inline-flex;gap:6px">
    <input type="checkbox" class="chip-avail" value="triple_captain" checked> Triple Captain</label>
  </span>
 </div>
 <div id="chip-advice" aria-live="polite"><p class="empty">Loading chip advice…</p></div>
 <h3 style="margin-top:22px">Captain ranking (next GW)</h3>
 <div id="captain-list"><p class="empty">Loading captain ranking…</p></div>
</div>
</section>

<section id="scenarios" aria-labelledby="scenarios-h">
<h2 id="scenarios-h">ILP vs greedy baseline</h2>
<div class="panel"><div class="tbl"><table><thead><tr><th scope="col">Method</th>
<th scope="col" class="num">Cost</th><th scope="col">Formation</th>
<th scope="col">Captain</th><th scope="col" class="num">Objective xPts</th>
<th scope="col" class="num">XI+captain xPts</th>
<th scope="col" class="num">GW{meta['next_gw']} XI+captain</th></tr></thead>
<tbody>
<tr><td>{html.escape(str(optimal['method']))}</td><td class="num">£{optimal['cost']:.1f}m</td>
<td>{optimal['formation']}</td><td>{html.escape(str(optimal['captain']))}</td>
<td class="num">{optimal['objective_xpts']:.2f}</td>
<td class="num">{optimal['xi_plus_captain_xpts']:.2f}</td>
<td class="num">{optimal['xi_plus_captain_xpts_next_gw']:.2f}</td></tr>
<tr><td>{html.escape(str(greedy['method']))}</td><td class="num">£{greedy['cost']:.1f}m</td>
<td>{greedy['formation']}</td><td>{html.escape(str(greedy['captain']))}</td>
<td class="num">{greedy['objective_xpts']:.2f}</td>
<td class="num">{greedy['xi_plus_captain_xpts']:.2f}</td>
<td class="num">{greedy['xi_plus_captain_xpts_next_gw']:.2f}</td></tr>
</tbody></table></div>
<p class="note">Objective = XI xPts + captain xPts (double) + 0.15 × bench xPts
over GW{meta['next_gw']}–{meta['horizon_end_gw']}. The greedy baseline picks by
xPts-per-million respecting all rules, then applies best-improving swaps until
stuck in a local optimum; its XI/captain are chosen optimally for its 15, so
the gap is purely squad selection. ILP is provably optimal for
this xPts model (CBC status: {html.escape(str(optimal['status']))}).</p></div>

<h2>Sensitivity scenarios — compare any two</h2>
<div class="panel">
{_scenario_chart(scenarios)}
<div class="tbl"><table><thead><tr><th scope="col">Scenario</th>
<th scope="col" class="num">Cost</th><th scope="col">Formation</th>
<th scope="col">Captain</th><th scope="col" class="num">Objective xPts</th>
<th scope="col" class="num">XI+captain xPts</th></tr></thead>
<tbody>{scen_rows}</tbody></table></div>
<div class="controls" style="margin-top:16px">
 <label>Compare<select id="scen-a"></select></label>
 <label>against<select id="scen-b"></select></label>
</div>
<div id="scen-diff" aria-live="polite" style="margin-top:12px"></div>
<p class="note">“No premium” excludes every player priced £12.0m+ (the
Haaland-type bracket); “No Haaland” excludes Haaland only. Extra budget buys
diminishing xPts — see README for interpretation and limitations. xPts are
model estimates, not guarantees; prices/form change daily, so re-run before
any deadline.</p>
</div>
</section>
</main></div>
<script>
"use strict";
const D={payload};
const $=id=>document.getElementById(id);
const fmt=(n,d=2)=>Number(n||0).toFixed(d);
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
const locks=new Set(),bans=new Set();
const byKey=new Map([...D.pool,...D.squad].map(p=>[p.key,p]));
const QUOTA={{GK:2,DEF:5,MID:5,FWD:3}};
function toggleBtn(p,kind){{
  const set=kind==="lock"?locks:bans,on=set.has(p.key);
  return `<button type="button" class="toggle ${{kind}}" data-${{kind}}="${{esc(p.key)}}"
   aria-pressed="${{on}}" aria-label="${{on?"Remove":""}} ${{kind}} ${{esc(p.name)}}">${{kind==="lock"?"🔒 Lock":"🚫 Ban"}}</button>`;
}}
function playerRows(list,showRole){{
  return `<table><thead><tr><th scope="col">Player</th><th scope="col">Team</th><th scope="col">Pos</th>
   ${{showRole?'<th scope="col">Role</th>':""}}<th scope="col" class="num">Cost</th>
   <th scope="col" class="num">xPts next</th><th scope="col" class="num">xPts horizon</th>
   <th scope="col" class="num">Form</th><th scope="col">Plan</th></tr></thead><tbody>
   ${{list.map(p=>`<tr class="${{p.role==="BENCH"?"bench":""}}">
    <td>${{esc(p.name)}}${{p.is_captain?' <span class="cap">(C)</span>':p.is_vice_captain?' <span class="cap">(VC)</span>':""}}
     ${{locks.has(p.key)?' <span class="badge good">locked</span>':""}}${{bans.has(p.key)?' <span class="badge bad">banned</span>':""}}</td>
    <td>${{esc(p.team)}}</td><td>${{esc(p.position)}}</td>
    ${{showRole?`<td>${{esc(p.role)}}${{p.bench_order?" "+esc(p.bench_order):""}}</td>`:""}}
    <td class="num">£${{fmt(p.cost,1)}}m</td><td class="num">${{fmt(p.xpts_next_gw)}}</td>
    <td class="num">${{fmt(p.xpts_horizon)}}</td><td class="num">${{fmt(p.form,1)}}</td>
    <td>${{toggleBtn(p,"lock")}}${{toggleBtn(p,"ban")}}</td></tr>`).join("")}}</tbody></table>`;
}}
function bindToggles(root){{
  root.querySelectorAll("[data-lock]").forEach(b=>b.onclick=()=>{{
    const k=b.dataset.lock;locks.has(k)?locks.delete(k):(locks.add(k),bans.delete(k));renderPlan();}});
  root.querySelectorAll("[data-ban]").forEach(b=>b.onclick=()=>{{
    const k=b.dataset.ban;bans.has(k)?bans.delete(k):(bans.add(k),locks.delete(k));renderPlan();}});
}}
/* Validation mirror of planner.validate_user_squad (planner-level checks). */
function validatePlan(){{
  const errors=[],budget=Number($("budget").value),capKey=$("captain").value,
        formation=$("formation").value;
  if(!Number.isFinite(budget)||budget<=0)errors.push("Budget must be a positive number.");
  const locked=[...locks].map(k=>byKey.get(k)).filter(Boolean);
  for(const pos of Object.keys(QUOTA)){{
    const n=locked.filter(p=>p.position===pos).length;
    if(n>QUOTA[pos])errors.push(`${{n}} locked ${{pos}} exceeds squad quota ${{QUOTA[pos]}}.`);
  }}
  const clubs={{}};locked.forEach(p=>clubs[p.team]=(clubs[p.team]||0)+1);
  for(const [team,n] of Object.entries(clubs))
    if(n>3)errors.push(`${{n}} locked players from ${{team}} > 3 per club.`);
  const lockCost=locked.reduce((s,p)=>s+p.cost,0);
  if(Number.isFinite(budget)&&lockCost>budget+1e-9)
    errors.push(`Locked players alone cost £${{fmt(lockCost,1)}}m, over the £${{fmt(budget,1)}}m budget.`);
  if(capKey&&bans.has(capKey))errors.push("Your forced captain is banned — unban or pick another captain.");
  if(formation){{
    const [d,m,f]=formation.split("-").map(Number);
    if(d+m+f!==10)errors.push(`Formation ${{formation}} does not total 11 with 1 GK.`);
  }}
  return errors;
}}
function shellQuote(name){{return '"'+String(name).replace(/"/g,'\\\\"')+'"';}}
function renderPlan(){{
  $("squad-table").innerHTML=playerRows(D.squad,true);bindToggles($("squad-table"));
  const q=$("pool-q").value.trim().toLowerCase();
  const pool=D.pool.filter(p=>!q||`${{p.name}} ${{p.team}} ${{p.position}}`.toLowerCase().includes(q)).slice(0,30);
  $("pool-table").innerHTML=pool.length?playerRows(pool,false)
    :`<p class="empty">No pool players match “${{esc(q)}}”. Clear the search to see the top 80.</p>`;
  bindToggles($("pool-table"));
  const names=set=>[...set].map(k=>byKey.get(k)?.name).filter(Boolean);
  const lockNames=names(locks),banNames=names(bans),cap=byKey.get($("captain").value);
  $("plan-summary").textContent=
    `${{lockNames.length}} locked${{lockNames.length?": "+lockNames.join(", "):""}} · `+
    `${{banNames.length}} banned${{banNames.length?": "+banNames.join(", "):""}}`+
    (cap?` · captain: ${{cap.name}}`:"")+
    ($("formation").value?` · formation ${{$("formation").value}}`:"");
  const errors=validatePlan();
  $("plan-errors").innerHTML=errors.length
    ?`<p class="viol" role="alert">⚠ ${{errors.map(esc).join("<br>⚠ ")}}</p>`
    :`<p class="ok">✓ Plan is legal so far (quotas, club cap, budget, captain/formation).</p>`;
  let cmd="python -m src.main";
  const budget=Number($("budget").value);
  if(Number.isFinite(budget)&&Math.abs(budget-D.budget)>1e-9)cmd+=` --budget ${{fmt(budget,1)}}`;
  lockNames.forEach(n=>cmd+=` --lock ${{shellQuote(n)}}`);
  banNames.forEach(n=>cmd+=` --ban ${{shellQuote(n)}}`);
  if(cap)cmd+=` --captain ${{shellQuote(cap.name)}}`;
  if($("formation").value)cmd+=` --formation ${{$("formation").value}}`;
  $("cmd").textContent=cmd;$("copy-cmd").disabled=errors.length>0;
}}
/* Chip advice mirror of planner.chip_planner. */
function chipAdvice(){{
  const xi=D.squad.filter(p=>p.role==="XI"),bench=D.squad.filter(p=>p.role==="BENCH");
  const unavail=xi.filter(p=>(p.availability??1)<=0.25),
        doubtful=xi.filter(p=>(p.availability??1)>0.25&&(p.availability??1)<1),
        blanking=xi.filter(p=>String(p.fixtures||"").split(";")[0].toUpperCase().includes("BLANK"));
  const problems=unavail.length+blanking.length,
        benchX=bench.reduce((s,p)=>s+(p.xpts_next_gw||0),0),
        capX=Math.max(...xi.map(p=>p.xpts_next_gw||0),0),
        ft=Math.max(0,Number($("ft").value)||0),bank=Number($("bank").value)||0,
        avail=new Set([...document.querySelectorAll(".chip-avail:checked")].map(c=>c.value));
  const out=[];
  const add=(chip,label,score,reasons)=>{{
    if(!avail.has(chip)){{out.push({{label,verdict:"unavailable",score:0,reasons:["chip already used / not available"]}});return;}}
    score=Math.max(0,Math.min(100,Math.round(score)));
    out.push({{label,score,verdict:score>=65?"play":score>=40?"consider":"hold",reasons}});
  }};
  let wc=problems*18+doubtful.length*6-Math.max(ft-1,0)*10;
  const wcR=[`${{problems}} XI player(s) unavailable/blanking, ${{doubtful.length}} doubtful`,
             `${{ft}} free transfer(s), £${{fmt(bank,1)}}m bank`];
  if(problems<=ft){{wcR.push("free transfers can fix this — save the wildcard");wc=Math.min(wc,30);}}
  add("wildcard","Wildcard",wc,wcR);
  add("free_hit","Free Hit",blanking.length*22+unavail.length*14,
    [`${{blanking.length}} XI blank(s), ${{unavail.length}} unavailable this week`,
     problems<=1?"squad is fine this week — a free hit would be wasted"
                :"one bad week in an otherwise healthy squad suits a free hit"]);
  add("bench_boost","Bench Boost",benchX*6.25-25,
    [`bench projects ${{fmt(benchX,1)}} xPts next GW (${{bench.length}} players)`,
     benchX>=16?"strong bench — bench boost territory (>=16)"
       :benchX>=12?"playable bench (>=12) if no better week is coming"
       :"weak bench — hold until it projects >=12, ideally 16+"]);
  add("triple_captain","Triple Captain",(capX-3.5)*17,
    [`best captain projects ${{fmt(capX,1)}} xPts next GW`,
     capX>=8?"elite captain ceiling (>=8) — triple captain territory"
       :capX>=6.5?"good captain week (>=6.5); a double gameweek would usually be better"
       :"ordinary captain week — hold for >=6.5, ideally 8+ or a double gameweek"]);
  return out;
}}
function renderChips(){{
  $("chip-advice").innerHTML=chipAdvice().map(a=>`<article class="advice ${{a.verdict}}">
   <b>${{esc(a.label)}} — ${{esc(a.verdict)}}${{a.verdict!=="unavailable"?` (score ${{a.score}}/100)`:""}}
   <span class="badge ${{a.verdict==="play"?"good":a.verdict==="consider"?"warn":"bad"}}">${{esc(a.verdict)}}</span></b>
   <p>${{a.reasons.map(esc).join(" · ")}}</p></article>`).join("");
  const ranking=(D.planner&&D.planner.captain_ranking)||[];
  $("captain-list").innerHTML=ranking.length?ranking.map((r,i)=>`<article class="advice ${{i===0?"play":i===1?"consider":""}}">
   <b>#${{i+1}} ${{esc(r.name)}} (${{esc(r.team)}}, ${{esc(r.position)}}) — ${{esc(r.role_suggestion.replace("_"," "))}}</b>
   <p>${{r.reasons.map(esc).join(" · ")}}</p></article>`).join("")
   :`<p class="empty">No captain ranking in this run.</p>`;
}}
function renderScenarios(){{
  const a=D.scenarios[Number($("scen-a").value)],b=D.scenarios[Number($("scen-b").value)];
  if(!a||!b){{$("scen-diff").innerHTML=`<p class="empty">No scenarios to compare in this run.</p>`;return;}}
  const d=a.objective_xpts-b.objective_xpts,dc=a.cost-b.cost;
  $("scen-diff").innerHTML=`<div class="tbl"><table><thead><tr><th scope="col"></th>
   <th scope="col">${{esc(a.label)}}</th><th scope="col">${{esc(b.label)}}</th><th scope="col">Difference</th></tr></thead>
   <tbody>
   <tr><td>Objective xPts</td><td>${{fmt(a.objective_xpts)}}</td><td>${{fmt(b.objective_xpts)}}</td>
    <td><strong>${{d>=0?"+":"−"}}${{fmt(Math.abs(d))}}</strong> for ${{esc(a.label)}}</td></tr>
   <tr><td>Cost</td><td>£${{fmt(a.cost,1)}}m</td><td>£${{fmt(b.cost,1)}}m</td>
    <td>${{dc>=0?"+":"−"}}£${{fmt(Math.abs(dc),1)}}m${{Math.abs(dc)>1e-9?` (${{fmt(d/dc)}} xPts per extra £m)`:""}}</td></tr>
   <tr><td>Formation / captain</td><td>${{esc(a.formation)}} / ${{esc(a.captain)}}</td>
    <td>${{esc(b.formation)}} / ${{esc(b.captain)}}</td><td>—</td></tr>
   </tbody></table></div>`;
}}
function init(){{
  if(!D.squad||!D.squad.length)throw new Error("No squad in the embedded data. Re-run python -m src.main.");
  $("captain").innerHTML='<option value="">Solver choice</option>'+
    [...D.pool].sort((a,b)=>String(a.name).localeCompare(String(b.name)))
    .map(p=>`<option value="${{esc(p.key)}}">${{esc(p.name)}} (${{esc(p.position)}}, ${{esc(p.team)}})</option>`).join("");
  const opts=D.scenarios.map((s,i)=>`<option value="${{i}}">${{esc(s.label)}}</option>`).join("");
  $("scen-a").innerHTML=opts;$("scen-b").innerHTML=opts;
  const baseIdx=Math.max(0,D.scenarios.findIndex(s=>String(s.label).startsWith("Base")));
  $("scen-a").value=String(baseIdx);
  $("scen-b").value=String(D.scenarios.length>1?(baseIdx===0?1:0):0);
  ["budget","formation","captain","pool-q"].forEach(id=>$(id).addEventListener("input",renderPlan));
  $("clear-plan").onclick=()=>{{locks.clear();bans.clear();$("captain").value="";
    $("formation").value="";$("pool-q").value="";renderPlan();}};
  $("copy-cmd").onclick=async()=>{{
    try{{await navigator.clipboard.writeText($("cmd").textContent);
      $("copy-note").textContent="Copied ✓";}}
    catch(e){{$("copy-note").textContent="Copy failed — select the command text manually.";}}
  }};
  ["ft","bank"].forEach(id=>$(id).addEventListener("input",renderChips));
  document.querySelectorAll(".chip-avail").forEach(c=>c.addEventListener("change",renderChips));
  ["scen-a","scen-b"].forEach(id=>$(id).addEventListener("change",renderScenarios));
  renderPlan();renderChips();renderScenarios();
}}
try{{init();}}catch(err){{const e=$("app-error");e.hidden=false;
  e.textContent="⚠ "+err.message+" The CSV/JSON outputs still contain the full data.";}}
</script></body></html>
"""
