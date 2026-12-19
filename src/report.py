"""Self-contained SVG junction diagram and printable HTML Authority Report generator.

Zero heavy PDF dependencies: open the generated HTML in any browser and use
Print -> Save as PDF to share with municipal engineers or traffic police.
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any


def _ttc_color(ttc: float, ttc_thr: float = 2.0) -> str:
    if ttc < 0.75:
        return "#dc2626"  # red
    if ttc < 1.25:
        return "#ea580c"  # orange
    if ttc < ttc_thr:
        return "#ca8a04"  # amber
    return "#16a34a"      # green


def render_topdown_svg(
    events: list[dict[str, Any]],
    cfg: dict[str, Any],
    width: int = 760,
    height: int = 440,
) -> str:
    """Render a vector top-down SVG of zones, marked crossings, and conflict points."""
    zones: dict[str, list[list[float]]] = cfg.get("zones", {})
    marked = set(cfg.get("marked_crossings", []))
    roi = cfg.get("calibration", {}).get("roi_m") or [[-6, -4], [16, -4], [16, 12], [-6, 12]]
    ttc_thr = float(cfg.get("near_miss", {}).get("ttc_threshold", 2.0))

    all_x = [float(p[0]) for p in roi] + [float(e["x_m"]) for e in events]
    all_y = [float(p[1]) for p in roi] + [float(e["y_m"]) for e in events]
    for poly in zones.values():
        all_x.extend(float(p[0]) for p in poly)
        all_y.extend(float(p[1]) for p in poly)

    x_min, x_max = min(all_x) - 1.0, max(all_x) + 1.0
    y_min, y_max = min(all_y) - 1.0, max(all_y) + 1.0
    pad = 42.0
    sx = (width - 2 * pad) / max(x_max - x_min, 1.0)
    sy = (height - 2 * pad) / max(y_max - y_min, 1.0)
    scale = min(sx, sy)
    off_x = (width - (x_max - x_min) * scale) / 2.0
    off_y = (height - (y_max - y_min) * scale) / 2.0

    def tx(x: float) -> float:
        return off_x + (x - x_min) * scale

    def ty(y: float) -> float:
        return height - (off_y + (y - y_min) * scale)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="background:#0f172a;border-radius:10px;font-family:system-ui,sans-serif;">',
        f'<text x="{width/2:.0f}" y="24" text-anchor="middle" fill="#e2e8f0" '
        'font-size="14" font-weight="600">Top-Down Calibrated Conflict Map (meters)</text>',
    ]

    # Subtle grid every 2 m
    gx = int(x_min)
    while gx <= int(x_max):
        px = tx(gx)
        parts.append(
            f'<line x1="{px:.1f}" y1="{pad:.1f}" x2="{px:.1f}" y2="{height-pad:.1f}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        gx += 2
    gy = int(y_min)
    while gy <= int(y_max):
        py = ty(gy)
        parts.append(
            f'<line x1="{pad:.1f}" y1="{py:.1f}" x2="{width-pad:.1f}" y2="{py:.1f}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        gy += 2

    # Zones
    for name, poly in zones.items():
        pts_str = " ".join(f"{tx(p[0]):.1f},{ty(p[1]):.1f}" for p in poly)
        cx = sum(tx(p[0]) for p in poly) / len(poly)
        cy = sum(ty(p[1]) for p in poly) / len(poly)
        if name in marked:
            fill, stroke, dash = "rgba(56,189,248,0.16)", "#38bdf8", "6,4"
        else:
            fill, stroke, dash = "rgba(148,163,184,0.10)", "#94a3b8", "4,4"
        parts.append(
            f'<polygon points="{pts_str}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="2" stroke-dasharray="{dash}"/>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" fill="#cbd5e1" '
            f'font-size="11" font-weight="600">{html.escape(name)}</text>'
        )

    # Event points
    for ev in events:
        px, py = tx(float(ev["x_m"])), ty(float(ev["y_m"]))
        col = _ttc_color(float(ev["min_ttc"]), ttc_thr)
        label = (
            f"Event #{ev['event_id']} ({ev['zone']}) | TTC={float(ev['min_ttc']):.2f}s | "
            f"dist={float(ev['min_dist']):.2f}m | {ev['veh_class']}"
        )
        parts.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{col}" '
            f'fill-opacity="0.88" stroke="#ffffff" stroke-width="1.2">'
            f'<title>{html.escape(label)}</title></circle>'
        )

    # Legend
    ly = height - 16
    legend_items = [
        ("#dc2626", "TTC < 0.75s"),
        ("#ea580c", "0.75–1.25s"),
        ("#ca8a04", f"1.25–{ttc_thr:.1f}s"),
        ("#38bdf8", "Marked crossing"),
    ]
    lx = 24
    for col, txt in legend_items:
        parts.append(f'<circle cx="{lx}" cy="{ly-4}" r="5" fill="{col}"/>')
        parts.append(f'<text x="{lx+10}" y="{ly}" fill="#cbd5e1" font-size="11">{html.escape(txt)}</text>')
        lx += 118

    parts.append("</svg>")
    return "\n".join(parts)


def build_authority_report_html(
    events: list[dict[str, Any]],
    hotspots: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
    cfg: dict[str, Any],
    summary: dict[str, Any] | None = None,
) -> str:
    """Build a standalone, printable HTML briefing report for road authorities."""
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    is_synth = bool((summary or {}).get("is_synthetic")) or any(
        bool(e.get("is_synthetic")) for e in events
    )
    video_name = html.escape(str((summary or {}).get("video") or (events[0]["video"] if events else "N/A")))
    worst_zone = html.escape(str(hotspots[0]["zone"])) if hotspots else "N/A"
    ttcs = sorted(float(e["min_ttc"]) for e in events)
    med_ttc = ttcs[len(ttcs) // 2] if ttcs else 0.0
    dracs = [float(e.get("max_drac", 0.0) or 0.0) for e in events]
    max_drac = max(dracs) if dracs else 0.0

    svg = render_topdown_svg(events, cfg)

    synth_banner = ""
    if is_synth:
        synth_banner = (
            '<div style="background:#fef3c7;border-left:5px solid #d97706;padding:12px 16px;'
            'border-radius:6px;margin-bottom:20px;color:#92400e;">'
            "<strong>Synthetic Demo Notice:</strong> This report was generated from "
            "<code>--demo-synthetic</code> trajectories for workflow verification only. "
            "Do not use synthetic figures for real-world policy or validation claims.</div>"
        )

    hs_rows = []
    for r in hotspots:
        rate = r.get("conflicts_per_100_crossings")
        rate_str = f"{rate:.1f}" if rate is not None else "—"
        hs_rows.append(
            f"<tr><td>#{r['rank']}</td><td><strong>{html.escape(str(r['zone']))}</strong></td>"
            f"<td>{r['events']}</td><td>{r['zone_score']:.2f}</td>"
            f"<td>{r['median_ttc_s']:.2f} s</td><td>{r['median_speed_kmh']:.1f} km/h</td>"
            f"<td>{r['pedestrian_crossings']}</td><td>{rate_str}</td></tr>"
        )

    rec_cards = []
    for rec in recommendations:
        p_col = {"High": "#dc2626", "Medium": "#d97706", "Low": "#64748b"}.get(
            str(rec.get("priority", "Medium")), "#2563eb"
        )
        rec_cards.append(
            '<div style="border:1px solid #e2e8f0;border-left:4px solid '
            f'{p_col};border-radius:6px;padding:12px 14px;margin-bottom:10px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<strong>[{html.escape(str(rec["zone"]))}] {html.escape(str(rec["recommendation"]))}</strong>'
            f'<span style="font-size:12px;color:{p_col};font-weight:700;">'
            f'{html.escape(str(rec.get("priority", "")))} · n={rec["event_count"]}</span></div>'
            f'<p style="margin:6px 0 0;color:#334155;font-size:13px;">'
            f'{html.escape(str(rec["rationale"]))}</p></div>'
        )

    sens_rows = []
    for s in (summary or {}).get("sensitivity", []):
        sens_rows.append(
            f"<tr><td>{s['ttc_threshold_s']:.2f} s</td><td>{s['events_retained']}</td>"
            f"<td><strong>{html.escape(str(s['top_zone']))}</strong></td>"
            f"<td>{html.escape(' > '.join(s['ranking']))}</td></tr>"
        )
    sens_section = ""
    if sens_rows:
        sens_section = (
            "<h2>4. Ranking Sensitivity Check</h2>"
            "<table><thead><tr><th>TTC Threshold</th><th>Events Retained</th>"
            "<th>#1 Zone</th><th>Full Ranking</th></tr></thead>"
            f"<tbody>{''.join(sens_rows)}</tbody></table>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SafeCross AI — Road Safety Priority Brief</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; color:#0f172a; max-width:960px; margin:28px auto; padding:0 20px; line-height:1.5; }}
  h1 {{ margin:0 0 4px; font-size:28px; }}
  h2 {{ margin-top:28px; border-bottom:2px solid #e2e8f0; padding-bottom:6px; font-size:18px; }}
  .sub {{ color:#475569; margin:0 0 20px; font-size:14px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:16px 0 24px; }}
  .kpi {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:12px; color:#64748b; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }}
  th, td {{ border:1px solid #e2e8f0; padding:8px 10px; text-align:left; }}
  th {{ background:#f1f5f9; font-weight:600; }}
  .foot {{ margin-top:32px; font-size:12px; color:#64748b; border-top:1px solid #e2e8f0; padding-top:12px; }}
  @media print {{ body {{ margin:0; max-width:none; }} }}
</style>
</head>
<body>
  <h1>🚸 SafeCross AI — Priority Intervention Brief</h1>
  <p class="sub">Video: <code>{video_name}</code> · Generated: {generated} · Print this page to save as PDF</p>
  {synth_banner}
  <div class="kpis">
    <div class="kpi"><div class="lbl">Flagged Near-Misses</div><div class="val">{len(events)}</div></div>
    <div class="kpi"><div class="lbl">Highest-Risk Zone</div><div class="val">{worst_zone}</div></div>
    <div class="kpi"><div class="lbl">Median Min TTC</div><div class="val">{med_ttc:.2f} s</div></div>
    <div class="kpi"><div class="lbl">Peak DRAC</div><div class="val">{max_drac:.1f} m/s²</div></div>
  </div>
  <h2>1. Ranked Hotspot Summary</h2>
  <table>
    <thead><tr><th>Rank</th><th>Zone</th><th>Events</th><th>Zone Score</th><th>Median TTC</th><th>Median Speed</th><th>Ped Crossings</th><th>Conflicts / 100 Crossings</th></tr></thead>
    <tbody>{''.join(hs_rows) if hs_rows else '<tr><td colspan="8">No events.</td></tr>'}</tbody>
  </table>
  <h2>2. Top-Down Conflict Distribution</h2>
  {svg}
  <h2>3. Suggested Interventions (Evidence-Backed)</h2>
  {''.join(rec_cards) if rec_cards else '<p>No recommendations generated.</p>'}
  {sens_section}
  <div class="foot">
    <strong>Methodology &amp; Limitations:</strong> SafeCross AI uses surrogate safety measures (TTC, CPA, DRAC, and PET)
    derived from single-camera ground-plane homography. Thresholds and weights are transparent heuristics requiring
    site-specific review before engineering action. <strong>Privacy:</strong> Safety analysis only — no facial recognition,
    license-plate reading, or individual ReID embeddings are stored.
  </div>
</body>
</html>"""


def write_report_artifacts(
    results_dir: str | Path,
    events: list[dict[str, Any]],
    hotspots: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
    cfg: dict[str, Any],
    summary: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``junction_map.svg`` and ``authority_report.html`` into ``results_dir``."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    svg_path = out / "junction_map.svg"
    html_path = out / "authority_report.html"
    svg_path.write_text(render_topdown_svg(events, cfg), encoding="utf-8")
    html_path.write_text(
        build_authority_report_html(events, hotspots, recommendations, cfg, summary=summary),
        encoding="utf-8",
    )
    return svg_path, html_path
