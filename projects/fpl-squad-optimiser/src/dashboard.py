"""Generate dashboard.html: a single standalone file (inline CSS/SVG, no JS
libraries, no external assets) with a pitch view of the optimal XI, the full
squad table, ILP-vs-greedy comparison and the sensitivity scenario chart."""
from __future__ import annotations

import html

CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
 margin:0;background:#0f172a;color:#e2e8f0}
.wrap{max-width:1080px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:28px 0 10px}
.sub{color:#94a3b8;font-size:14px;margin-bottom:18px}
.cards{display:flex;flex-wrap:wrap;gap:12px}
.card{background:#1e293b;border:1px solid #334155;border-radius:10px;
 padding:14px 18px;min-width:150px;flex:1}
.card .v{font-size:24px;font-weight:700}.card .k{color:#94a3b8;font-size:12px;
 text-transform:uppercase;letter-spacing:.05em}
.pitch{background:linear-gradient(#15803d,#166534);border:2px solid #e2e8f0;
 border-radius:12px;padding:18px 8px;position:relative}
.pitch:before{content:"";position:absolute;left:8px;right:8px;top:50%;
 border-top:2px solid rgba(255,255,255,.5)}
.row{display:flex;justify-content:space-evenly;margin:14px 0;position:relative}
.player{background:rgba(15,23,42,.88);border:1px solid #475569;border-radius:8px;
 padding:7px 10px;text-align:center;min-width:104px}
.player .n{font-weight:700;font-size:14px}.player .m{color:#cbd5e1;font-size:12px}
.cap{color:#facc15;font-weight:800}
table{border-collapse:collapse;width:100%;font-size:13.5px;background:#1e293b}
th,td{padding:7px 9px;border-bottom:1px solid #334155;text-align:left}
th{color:#94a3b8;text-transform:uppercase;font-size:11px;letter-spacing:.05em}
td.num,th.num{text-align:right}
tr.bench{opacity:.75} .note{color:#94a3b8;font-size:13px;line-height:1.55}
a{color:#38bdf8}
"""


def _player_chip(p: dict) -> str:
    badge = ' <span class="cap">(C)</span>' if p["is_captain"] else (
        ' <span class="cap">(VC)</span>' if p["is_vice_captain"] else "")
    return (f'<div class="player"><div class="n">{html.escape(p["name"])}{badge}</div>'
            f'<div class="m">{p["team"]} · {p["position"]} · £{p["cost"]:.1f}m</div>'
            f'<div class="m">{p["xpts_horizon"]:.1f} xPts</div></div>')


def _scenario_chart(scenarios: list[dict]) -> str:
    """Inline SVG horizontal bar chart of objective xPts per scenario."""
    vals = [s["objective_xpts"] for s in scenarios]
    lo, hi = min(vals) * 0.92, max(vals) * 1.01
    if hi <= lo:  # all-zero / equal objectives: avoid dividing by zero
        hi = lo + 1.0
    width, row_h, label_w = 980, 34, 300
    bars = []
    for i, s in enumerate(scenarios):
        y = i * row_h + 6
        w = (s["objective_xpts"] - lo) / (hi - lo) * (width - label_w - 90)
        colour = "#38bdf8" if s["label"].startswith("Base") else "#64748b"
        bars.append(
            f'<text x="0" y="{y + 16}" fill="#e2e8f0" font-size="13">'
            f'{html.escape(s["label"])}</text>'
            f'<rect x="{label_w}" y="{y}" width="{w:.0f}" height="20" rx="4" '
            f'fill="{colour}"/>'
            f'<text x="{label_w + w + 8:.0f}" y="{y + 16}" fill="#e2e8f0" '
            f'font-size="13">{s["objective_xpts"]:.1f}</text>')
    height = len(scenarios) * row_h + 12
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
            f'aria-label="Scenario objective xPts chart">{"".join(bars)}</svg>')


def render_dashboard(meta: dict, optimal: dict, greedy: dict,
                     scenarios: list[dict]) -> str:
    xi = [p for p in optimal["squad"] if p["role"] == "XI"]
    bench = sorted([p for p in optimal["squad"] if p["role"] == "BENCH"],
                   key=lambda p: p["bench_order"])
    rows_pitch = "".join(
        '<div class="row">' + "".join(_player_chip(p) for p in xi
                                      if p["position"] == pos) + "</div>"
        for pos in ("FWD", "MID", "DEF", "GK"))
    bench_row = ('<div class="row">' + "".join(
        f'<div class="player"><div class="n">{p["bench_order"]}. '
        f'{html.escape(p["name"])}</div><div class="m">{p["team"]} · '
        f'{p["position"]} · £{p["cost"]:.1f}m</div>'
        f'<div class="m">{p["xpts_horizon"]:.1f} xPts</div></div>'
        for p in bench) + "</div>")

    table_rows = ""
    for p in optimal["squad"]:
        role = p["role"] + (f' {p["bench_order"]}' if p["role"] == "BENCH" else "")
        if p["is_captain"]:
            role += " (C)"
        elif p["is_vice_captain"]:
            role += " (VC)"
        table_rows += (
            f'<tr class="{"bench" if p["role"] == "BENCH" else ""}">'
            f'<td>{html.escape(p["name"])}</td><td>{p["team"]}</td>'
            f'<td>{p["position"]}</td><td>{role}</td>'
            f'<td class="num">£{p["cost"]:.1f}m</td>'
            f'<td class="num">{p["xpts_next_gw"]:.2f}</td>'
            f'<td class="num">{p["xpts_horizon"]:.2f}</td>'
            f'<td class="num">{p["form"]:.1f}</td>'
            f'<td class="num">{p["xgi_per_90"]:.2f}</td>'
            f'<td class="num">{p["minutes"]}</td>'
            f'<td>{html.escape(p["fixtures"])}</td></tr>')

    scen_rows = "".join(
        f'<tr><td>{html.escape(s["label"])}</td>'
        f'<td class="num">£{s["cost"]:.1f}m</td><td>{s["formation"]}</td>'
        f'<td>{html.escape(s["captain"])}</td>'
        f'<td class="num">{s["objective_xpts"]:.2f}</td>'
        f'<td class="num">{s["xi_plus_captain_xpts"]:.2f}</td></tr>'
        for s in scenarios)
    gap = optimal["objective_xpts"] - greedy["objective_xpts"]
    gap_pct = 100 * gap / greedy["objective_xpts"] if greedy["objective_xpts"] else 0

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FPL Squad Optimiser — GW{meta['next_gw']}–{meta['horizon_end_gw']}</title>
<style>{CSS}</style></head><body><div class="wrap">
<h1>FPL Squad Optimiser</h1>
<div class="sub">Integer programming (PuLP/CBC) on live official FPL API data ·
retrieved {html.escape(meta['retrieved_at'])} · current GW{meta['current_gw']},
optimising for GW{meta['next_gw']}–{meta['horizon_end_gw']} ({meta['horizon']} GW horizon) ·
xPts = transparent model (form, xGI/90, minutes reliability, fixture difficulty,
availability) — see README.</div>

<div class="cards">
<div class="card"><div class="v">£{optimal['cost']:.1f}m</div><div class="k">Squad cost / £{optimal['budget']:.1f}m</div></div>
<div class="card"><div class="v">{optimal['formation']}</div><div class="k">Formation</div></div>
<div class="card"><div class="v">{html.escape(optimal['captain'])}</div><div class="k">Captain (VC {html.escape(optimal['vice_captain'])})</div></div>
<div class="card"><div class="v">{optimal['xi_plus_captain_xpts']:.1f}</div><div class="k">XI + captain xPts ({meta['horizon']} GW)</div></div>
<div class="card"><div class="v">{optimal['xi_plus_captain_xpts_next_gw']:.1f}</div><div class="k">XI + captain xPts (GW{meta['next_gw']})</div></div>
<div class="card"><div class="v">+{gap:.1f} ({gap_pct:.1f}%)</div><div class="k">Objective vs greedy baseline</div></div>
</div>

<h2>Optimal XI — {optimal['formation']}</h2>
<div class="pitch">{rows_pitch}</div>
<h2>Bench (auto-sub order)</h2>
<div class="pitch">{bench_row}</div>

<h2>Squad detail</h2>
<table><thead><tr><th>Player</th><th>Team</th><th>Pos</th><th>Role</th>
<th class="num">Cost</th><th class="num">xPts GW{meta['next_gw']}</th>
<th class="num">xPts {meta['horizon']}GW</th><th class="num">Form</th>
<th class="num">xGI/90</th><th class="num">Mins</th><th>Fixtures</th></tr></thead>
<tbody>{table_rows}</tbody></table>

<h2>ILP vs greedy baseline</h2>
<table><thead><tr><th>Method</th><th class="num">Cost</th><th>Formation</th>
<th>Captain</th><th class="num">Objective xPts</th>
<th class="num">XI+captain xPts</th><th class="num">GW{meta['next_gw']} XI+captain</th></tr></thead>
<tbody>
<tr><td>{html.escape(optimal['method'])}</td><td class="num">£{optimal['cost']:.1f}m</td>
<td>{optimal['formation']}</td><td>{html.escape(optimal['captain'])}</td>
<td class="num">{optimal['objective_xpts']:.2f}</td>
<td class="num">{optimal['xi_plus_captain_xpts']:.2f}</td>
<td class="num">{optimal['xi_plus_captain_xpts_next_gw']:.2f}</td></tr>
<tr><td>{html.escape(greedy['method'])}</td><td class="num">£{greedy['cost']:.1f}m</td>
<td>{greedy['formation']}</td><td>{html.escape(greedy['captain'])}</td>
<td class="num">{greedy['objective_xpts']:.2f}</td>
<td class="num">{greedy['xi_plus_captain_xpts']:.2f}</td>
<td class="num">{greedy['xi_plus_captain_xpts_next_gw']:.2f}</td></tr>
</tbody></table>
<p class="note">Objective = XI xPts + captain xPts (double) + 0.15 × bench xPts
over GW{meta['next_gw']}–{meta['horizon_end_gw']}. The greedy baseline picks by
xPts-per-million respecting all rules, then applies best-improving swaps until
stuck in a local optimum; its XI/captain are chosen optimally for its 15, so
the gap is purely squad selection. ILP is provably optimal for
this xPts model (CBC status: {html.escape(optimal['status'])}).</p>

<h2>Sensitivity scenarios</h2>
{_scenario_chart(scenarios)}
<table><thead><tr><th>Scenario</th><th class="num">Cost</th><th>Formation</th>
<th>Captain</th><th class="num">Objective xPts</th>
<th class="num">XI+captain xPts</th></tr></thead>
<tbody>{scen_rows}</tbody></table>
<p class="note">“No premium” excludes every player priced £12.0m+ (the
Haaland-type bracket); “No Haaland” excludes Haaland only. Extra budget buys
diminishing xPts — see README for interpretation and limitations. xPts are
model estimates, not guarantees; prices/form change daily, so re-run before
any deadline.</p>
</div></body></html>
"""
