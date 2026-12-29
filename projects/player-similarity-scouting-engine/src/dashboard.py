"""Standalone dashboard.html: no CDN, no external assets.

- PCA archetype scatter rendered server-side as SVG (all players).
- Similarity explorer: embedded JSON for the top players by total points;
  radar charts are drawn as SVG in the browser from position percentiles,
  with an optional second player overlaid for comparison.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

try:
    from .features import RADAR_AXES
    from .similarity import similar_players
except ImportError:
    from features import RADAR_AXES
    from similarity import similar_players

PALETTE = ["#f59e0b", "#38bdf8", "#a78bfa", "#34d399", "#f87171",
           "#facc15", "#fb7185", "#4ade80", "#60a5fa", "#e879f9"]
RADAR_COLS = [f"radar_{a.lower().replace(' ', '_')}" for a in RADAR_AXES]


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def _scatter_svg(df: pd.DataFrame, metrics: dict, width: int = 920, height: int = 560) -> str:
    pad = 56
    x_min, x_max = df["pc1"].min(), df["pc1"].max()
    y_min, y_max = df["pc2"].min(), df["pc2"].max()
    sx = lambda v: pad + (v - x_min) / (x_max - x_min) * (width - 2 * pad)
    sy = lambda v: height - pad - (v - y_min) / (y_max - y_min) * (height - 2 * pad)
    var = metrics["pca"]["explained_variance_ratio"]
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="PCA scatter coloured by archetype" class="scatter">']
    # zero axes
    parts.append(f'<line x1="{sx(0):.1f}" y1="{pad}" x2="{sx(0):.1f}" y2="{height-pad}" class="axis"/>')
    parts.append(f'<line x1="{pad}" y1="{sy(0):.1f}" x2="{width-pad}" y2="{sy(0):.1f}" class="axis"/>')
    for row in df.itertuples():
        colour = PALETTE[int(row.archetype_id) % len(PALETTE)]
        parts.append(
            f'<circle cx="{sx(row.pc1):.1f}" cy="{sy(row.pc2):.1f}" r="4.2" '
            f'fill="{colour}" fill-opacity="0.78" stroke="#0b1220" stroke-width="0.6">'
            f'<title>{_esc(row.name)} ({_esc(row.team)}, {_esc(row.position)}) — '
            f'{_esc(row.archetype)}</title></circle>')
    for row in df.nlargest(14, "total_points").itertuples():
        parts.append(f'<text x="{sx(row.pc1)+7:.1f}" y="{sy(row.pc2)-6:.1f}" '
                     f'class="point-label">{_esc(row.name)}</text>')
    parts.append(f'<text x="{width/2}" y="{height-14}" class="axis-label">'
                 f'PC1 ({var[0]*100:.1f}% of variance) — attacking output / BPS →</text>')
    parts.append(f'<text x="16" y="{height/2}" class="axis-label" '
                 f'transform="rotate(-90 16 {height/2})">'
                 f'PC2 ({var[1]*100:.1f}% of variance) — goals conceded vs clean sheets →</text>')
    parts.append("</svg>")
    return "".join(parts)


def _explorer_payload(df: pd.DataFrame, x_scaled, top_n: int = 80) -> list[dict]:
    payload = []
    df = df.reset_index(drop=True)
    for row in df.nlargest(top_n, "total_points").itertuples():
        # Target by row index: web names can be duplicated in the pool, and
        # a name lookup would return (or reject) the wrong player.
        _, neighbours = similar_players(df, row.name, top=10,
                                        x_scaled=x_scaled, index=row.Index)
        payload.append({
            "name": row.name, "team": row.team, "position": row.position,
            "price": round(float(row.price), 1), "minutes": int(row.minutes),
            "points": int(row.total_points),
            "points_per90": round(float(row.points_per90), 2),
            "archetype": row.archetype,
            "radar": [round(float(getattr(row, c)), 1) for c in RADAR_COLS],
            "neighbours": [{
                "name": n.name, "team": n.team, "position": n.position,
                "price": round(float(n.price), 1), "minutes": int(n.minutes),
                "points_per90": round(float(n.points_per90), 2),
                # radar lets the scout panel role-fit lookalikes too
                "radar": [round(float(getattr(n, c)), 1) for c in RADAR_COLS],
                "similarity": round(float(n.similarity), 3),
                "archetype": n.archetype,
            } for n in neighbours.itertuples()],
        })
    return payload


def render_dashboard(df: pd.DataFrame, metrics: dict, x_scaled) -> str:
    meta = metrics["snapshot"]
    gw = (meta.get("current_gameweek") or {}).get("name", "current GW")
    payload = _explorer_payload(df, x_scaled, metrics.get("dashboard_top_players", 80))
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    axes_json = json.dumps(list(RADAR_AXES.keys()))

    legend = "".join(
        f'<span class="legend-item"><span class="dot" '
        f'style="background:{PALETTE[a["archetype_id"] % len(PALETTE)]}"></span>'
        f'{_esc(a["name"])} (n={a["size"]})</span>'
        for a in metrics["archetypes"])

    cards = ""
    for a in metrics["archetypes"]:
        mix = ", ".join(f"{p} {n}" for p, n in a["position_mix"].items())
        traits = ", ".join(t.replace("_per90", "").replace("_", " ") for t in a["top_traits"])
        exemplars = ", ".join(f'{e["name"]} ({e["team"]})'
                              for e in a["exemplars_closest_to_centroid"])
        top = ", ".join(f'{e["name"]} ({e["total_points"]} pts)' for e in a["top_by_points"])
        cards += f"""<article class="card">
          <h3><span class="dot" style="background:{PALETTE[a['archetype_id'] % len(PALETTE)]}"></span>{_esc(a['name'])}</h3>
          <p class="muted">{a['size']} players · {mix} · mean price £{a['mean_price']:.1f}m ·
             {a['mean_points_per90']:.2f} pts/90</p>
          <p><strong>Defining traits:</strong> {_esc(traits)}</p>
          <p><strong>Closest to centroid:</strong> {_esc(exemplars)}</p>
          <p><strong>Top by points:</strong> {_esc(top)}</p></article>"""

    k_rows = "".join(
        f'<tr{" class=chosen" if r["k"] == metrics["kmeans"]["chosen_k"] else ""}>'
        f'<td>{r["k"]}</td><td>{r["inertia"]:.0f}</td><td>{r["silhouette"]:.3f}</td>'
        f'<td>{r["knee_distance"]:.3f}</td><td>{", ".join(map(str, r["cluster_sizes"]))}</td></tr>'
        for r in metrics["kmeans"]["k_selection"])

    example_rows = ""
    for ex in metrics.get("example_queries", [])[:1]:
        for n in ex["neighbours"]:
            example_rows += (f'<tr><td>{_esc(n["name"])}</td><td>{_esc(n["team"])}</td>'
                             f'<td>£{n["price"]:.1f}m</td><td>{n["minutes"]}</td>'
                             f'<td>{n["similarity"]:.3f}</td>'
                             f'<td>{n["points_per90"]:.2f}</td></tr>')

    var = metrics["pca"]["explained_variance_ratio"]
    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Player Similarity &amp; Scouting Engine — Soham Dhuri</title>
<style>
 body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b1220;color:#e5edf7;
      margin:0;padding:28px;line-height:1.55}}
 main{{max-width:1080px;margin:auto}} h1{{margin-bottom:4px}} h2{{margin-top:36px}}
 .muted{{color:#94a3b8}} .card{{background:#111c30;border:1px solid #1e2c47;border-radius:14px;padding:16px 20px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}}
 .stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:20px 0}}
 .stat{{background:#111c30;border:1px solid #1e2c47;border-radius:12px;padding:14px}}
 .stat b{{font-size:1.5rem;display:block}} .dot{{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:7px}}
 .legend-item{{margin-right:16px;white-space:nowrap}} .scatter{{width:100%;height:auto;background:#0e1830;border-radius:14px}}
 .axis{{stroke:#334155;stroke-dasharray:4 4}} .axis-label{{fill:#94a3b8;font-size:13px;text-anchor:middle}}
 .point-label{{fill:#e5edf7;font-size:11.5px;font-weight:600}}
 table{{border-collapse:collapse;width:100%;margin:12px 0}} th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid #1e2c47}}
 tr.chosen td{{background:#1d2f52;font-weight:700}}
 select{{background:#111c30;color:#e5edf7;border:1px solid #334155;border-radius:8px;padding:8px;font-size:1rem}}
 .explorer{{display:grid;grid-template-columns:minmax(300px,460px) 1fr;gap:24px;align-items:start}}
 @media(max-width:820px){{.explorer{{grid-template-columns:1fr}}}}
 footer{{color:#94a3b8;font-size:.92rem;margin-top:40px;border-top:1px solid #1e2c47;padding-top:16px}}
 code{{background:#1e2c47;padding:1px 6px;border-radius:5px}}
</style></head><body><main>
<h1>Player Similarity &amp; Scouting Engine ⚽🔍</h1>
<p class="muted">Portfolio project — Soham Dhuri. Who plays like whom, what archetypes exist,
and where are the cheaper lookalikes? Built from the official FPL API.</p>
<p><strong>Snapshot:</strong> {_esc(meta['fetched_at_ist'])} · {_esc(gw)} (in progress at fetch) ·
   pool = players with ≥ {metrics['pool']['min_minutes']} minutes ·
   similarity is position-filtered cosine similarity on scaled per-90 profiles.</p>

<section class="stats">
 <div class="stat"><b>{metrics['pool']['players']}</b>players in pool</div>
 <div class="stat"><b>{metrics['kmeans']['chosen_k']}</b>KMeans archetypes</div>
 <div class="stat"><b>{metrics['pca']['cumulative_variance_pc1_pc2']*100:.1f}%</b>variance in PC1+PC2</div>
 <div class="stat"><b>{len(metrics['model_features'])}</b>model features (per-90)</div>
</section>

<h2>Similarity explorer — top {len(payload)} players by points</h2>
<p class="muted">Radar axes are position percentiles (100 = best in position; conceded/cards inverted).
Pick a second player to overlay. Neighbours are same-position only.</p>
<p><label for="playerA">Player <select id="playerA"></select></label>
   <label for="playerB">Compare with <select id="playerB"></select></label></p>
<div class="explorer">
 <div><svg id="radar" viewBox="0 0 460 430" role="img" aria-label="Percentile radar chart comparing selected players"></svg>
      <p id="playerMeta" class="muted"></p></div>
 <div><h3 id="neighbourTitle"></h3>
      <table><thead><tr><th>Player</th><th>Team</th><th>Price</th><th>Minutes</th><th>Similarity</th><th>Pts/90</th><th>Archetype</th></tr></thead>
      <tbody id="neighbours"></tbody></table></div>
</div>

<h2>Archetype map (PCA)</h2>
<p>{legend}</p>
{_scatter_svg(df, metrics)}
<p class="muted">PC1 ({var[0]*100:.1f}%) is attacking output/BPS; PC2 ({var[1]*100:.1f}%) separates
clean-sheet context from goals-conceded context. Hover a point for the player.
Two PCs keep {metrics['pca']['cumulative_variance_pc1_pc2']*100:.1f}% of variance — the map is a
summary, not the full profile; neighbours are computed in the full {len(metrics['model_features'])}-feature space.</p>

<h2>Archetypes (k = {metrics['kmeans']['chosen_k']})</h2>
<div class="grid">{cards}</div>

<h2>Choosing k</h2>
<table><thead><tr><th>k</th><th>Inertia</th><th>Silhouette</th><th>Knee distance</th><th>Cluster sizes</th></tr></thead>
<tbody>{k_rows}</tbody></table>
<p class="muted">{_esc(metrics['kmeans']['selection_rationale'])}</p>

<h2>Worked example — most similar to Haaland (FWD only)</h2>
<table><thead><tr><th>Player</th><th>Team</th><th>Price</th><th>Minutes</th><th>Similarity</th><th>Pts/90</th></tr></thead>
<tbody>{example_rows}</tbody></table>
<p class="muted">Similarity measures profile <em>shape</em>, not quality: a lookalike can be far
cheaper and less productive. That gap is exactly the scouting question. Reproduce with
<code>python src/find_similar.py "Haaland" --top 10</code>.</p>

<footer>
<p><strong>Method:</strong> per-90 features → winsorise 1–99% → StandardScaler → PCA + KMeans;
cosine neighbours in scaled space, same position. Percentiles within position.</p>
<p><strong>Limitations:</strong> FPL aggregates only (no tracking/event data, no opponent or
home/away splits); team context (clean sheets, goals conceded) is baked into defender/GK
profiles; per-90 rates at 450 minutes are still noisy; similarity ≠ future performance.
Not betting advice.</p>
<p>Source: {_esc(meta['source_url'])} · fetched {_esc(meta['fetched_at_ist'])}.</p>
</footer>
</main>
<script>
const PLAYERS = {payload_json};
const AXES = {axes_json};
const selA = document.getElementById('playerA'), selB = document.getElementById('playerB');
PLAYERS.forEach((p,i)=>{{ selA.add(new Option(p.name+' ('+p.team+', '+p.position+')', i));
                         selB.add(new Option(p.name+' ('+p.team+', '+p.position+')', i)); }});
selB.insertBefore(new Option('— none —', -1), selB.firstChild); selB.value = -1;
const haaland = PLAYERS.findIndex(p=>p.name==='Haaland'); if (haaland>=0) selA.value = haaland;
function radarSVG(series){{
  const cx=230, cy=205, R=140, n=AXES.length;
  const pt=(i,v)=>{{const a=-Math.PI/2+2*Math.PI*i/n; return [cx+R*v/100*Math.cos(a), cy+R*v/100*Math.sin(a)];}};
  let s='';
  [25,50,75,100].forEach(g=>{{ s+='<polygon points="'+AXES.map((_,i)=>pt(i,g).join(',')).join(' ')+
    '" fill="none" stroke="#334155" stroke-width="1"/>'; }});
  AXES.forEach((label,i)=>{{ const [x,y]=pt(i,118), [gx,gy]=pt(i,100);
    s+='<line x1="'+cx+'" y1="'+cy+'" x2="'+gx+'" y2="'+gy+'" stroke="#334155"/>';
    s+='<text x="'+x+'" y="'+y+'" fill="#cbd5e1" font-size="12" text-anchor="middle">'+label+'</text>'; }});
  const colours=['#f59e0b','#38bdf8'];
  series.forEach((p,si)=>{{ if(!p) return;
    s+='<polygon points="'+p.radar.map((v,i)=>pt(i,v).join(',')).join(' ')+
       '" fill="'+colours[si]+'" fill-opacity="0.28" stroke="'+colours[si]+'" stroke-width="2.5"/>';
    p.radar.forEach((v,i)=>{{const [x,y]=pt(i,v);
      s+='<circle cx="'+x+'" cy="'+y+'" r="3.5" fill="'+colours[si]+'"><title>'+AXES[i]+': '+v+'</title></circle>';}});
    s+='<text x="'+(18+si*190)+'" y="24" fill="'+colours[si]+'" font-size="14" font-weight="700">'+p.name+'</text>';
  }});
  return s;
}}
function render(){{
  const a=PLAYERS[selA.value], b=selB.value>=0?PLAYERS[selB.value]:null;
  document.getElementById('radar').innerHTML=radarSVG([a,b]);
  document.getElementById('playerMeta').textContent =
    a.name+' · '+a.team+' · '+a.position+' · £'+a.price.toFixed(1)+'m · '+a.minutes+' mins · '+
    a.points+' pts ('+a.points_per90.toFixed(2)+'/90) · '+a.archetype;
  document.getElementById('neighbourTitle').textContent='Most similar to '+a.name+' ('+a.position+' only)';
  document.getElementById('neighbours').innerHTML=a.neighbours.map(n=>
    '<tr><td>'+n.name+'</td><td>'+n.team+'</td><td>£'+n.price.toFixed(1)+'m</td><td>'+n.minutes+'</td><td>'+
    n.similarity.toFixed(3)+'</td><td>'+n.points_per90.toFixed(2)+'</td><td>'+n.archetype+'</td></tr>').join('');
}}
selA.addEventListener('change',render); selB.addEventListener('change',render); render();
</script></body></html>"""
    panel = (Path(__file__).parent / "dashboard_panel.html").read_text()
    section, _, script = panel.partition("<script>")
    return (html_doc.replace("</main>", section + "</main>")
                    .replace("</body>", "<script>" + script + "</body>"))
