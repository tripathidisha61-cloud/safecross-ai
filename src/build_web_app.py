"""Build a complete, self-contained interactive SafeCross AI web app (results/index.html).

Embeds the latest pipeline outputs (events, exposure, synchronized trajectory
replays, zones, config, and run summary) into a zero-dependency HTML/JS app:
  1. Overview & Pipeline   — Problem (sourced MoRTH 2023 / WHO 2023 stats), pipeline flow, positioning
  2. Hotspots & Heatmap    — Ranked zones (raw + /100 crossings), heatmap glow SVG, vehicle/TTC/hourly charts
  3. Events & Live Replay  — 60fps HTML5 Canvas replay of actual pedestrian-vehicle tracks + manual labeling
  4. Recommendations       — Evidence-backed fixes with one-click jump to worst-event replay
  5. Validation & Sweep    — Live TP/FP/Precision, threshold sweep, ablation study, sensitivity check
  6. Method, Ethics & Plan — All formulas, weights, limitations, privacy, roadmap & licenses
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml


def _load_csv_dicts(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_interactive_dashboard(
    results_dir: str | Path = "results",
    config_path: str | Path = "config/config.yaml",
) -> Path:
    rdir = Path(results_dir)
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    events = _load_csv_dicts(rdir / "events.csv")
    exposure = _load_csv_dicts(rdir / "exposure.csv")
    summary_path = rdir / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    replays_path = rdir / "replays.json"
    replays = json.loads(replays_path.read_text(encoding="utf-8")) if replays_path.exists() else {}

    payload = {
        "events": events,
        "exposure": exposure,
        "replays": replays,
        "config": {
            "near_miss": cfg.get("near_miss", {}),
            "scoring": cfg.get("scoring", {}),
            "recommendation": cfg.get("recommendation", {}),
            "zones": cfg.get("zones", {}),
            "marked_crossings": cfg.get("marked_crossings", []),
            "road_polygon": cfg.get("road_polygon", []),
            "roi_m": cfg.get("calibration", {}).get("roi_m", [[-6, -4], [16, -4], [16, 12], [-6, 12]]),
        },
        "summary": summary,
    }
    data_json = json.dumps(payload).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SafeCross AI — Preventive Pedestrian Safety Platform</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #0f172a;
    --panel-2: #162238;
    --border: #243550;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #0ea5e9;
    --danger: #ef4444;
    --warn: #f59e0b;
    --ok: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }}
  header {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 15px 24px;
    background: var(--panel);
    border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 20;
  }}
  header h1 {{ margin: 0; font-size: 21px; display: flex; align-items: center; gap: 10px; }}
  header p {{ margin: 2px 0 0; color: var(--muted); font-size: 12.5px; }}
  .hdr-actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .btn {{
    display: inline-flex; align-items: center; gap: 6px; padding: 7px 13px; border-radius: 8px;
    border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    font-size: 12.5px; font-weight: 600; text-decoration: none; cursor: pointer;
  }}
  .btn:hover {{ border-color: var(--accent); color: #fff; }}
  .btn-primary {{ background: #0284c7; border-color: #0284c7; color: #fff; }}
  .btn-primary:hover {{ background: #0369a1; }}
  .layout {{
    display: grid; grid-template-columns: 272px 1fr; gap: 18px;
    padding: 18px 22px; max-width: 1520px; margin: 0 auto;
  }}
  main, .card, .stat-card {{ min-width: 0; }}
  aside {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; align-self: start; position: sticky; top: 82px;
  }}
  @media (max-width: 980px) {{
    .layout {{ grid-template-columns: 1fr; padding: 12px; gap: 12px; }}
    aside {{ position: static; }}
  }}
  @media (max-width: 600px) {{
    header {{ position: static; padding: 12px 14px; }}
    header h1 {{ font-size: 18px; flex-wrap: wrap; }}
    .hdr-actions {{ width: 100%; }}
    .hdr-actions .btn {{ flex: 1 1 auto; justify-content: center; font-size: 12px; padding: 7px 10px; }}
    .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }}
    .kpi {{ padding: 10px 11px; }}
    .kpi .val {{ font-size: 18px; overflow-wrap: anywhere; }}
    .tab {{ padding: 8px 10px; font-size: 12px; }}
    .card {{ padding: 12px; }}
    .stat-card .big {{ font-size: 23px; }}
    .replay-ctrls input[type=range] {{ min-width: 100px; }}
    .pipe-step {{ font-size: 11px; padding: 6px 8px; }}
  }}
  aside h2 {{
    font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--accent); margin: 0 0 12px;
  }}
  .ctrl {{ margin-bottom: 14px; }}
  .ctrl label {{ display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 5px; }}
  .ctrl input[type=range] {{ width: 100%; accent-color: var(--accent); }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .chip {{
    font-size: 11.5px; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--panel-2); color: var(--muted);
    cursor: pointer; user-select: none;
  }}
  .chip.active {{ background: rgba(56,189,248,0.18); border-color: var(--accent); color: #e0f2fe; }}
  .banner {{
    grid-column: 1 / -1; background: rgba(245,158,11,0.10);
    border: 1px solid rgba(245,158,11,0.45); color: #fde68a;
    border-radius: 10px; padding: 9px 14px; font-size: 12.5px;
  }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border); border-radius: 12px; padding: 13px 15px;
  }}
  .kpi .lbl {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  .kpi .sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .tabs {{
    display: flex; gap: 4px; border-bottom: 1px solid var(--border);
    margin-bottom: 16px; flex-wrap: wrap;
  }}
  .tab {{
    padding: 9px 14px; font-size: 13px; font-weight: 600; color: var(--muted);
    border: none; background: transparent; cursor: pointer; border-bottom: 2px solid transparent;
  }}
  .tab:hover {{ color: #fff; }}
  .tab.active {{ color: var(--accent); border-bottom-color: var(--accent); }}
  .grid-2 {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 14px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
  @media (max-width: 1140px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; margin-bottom: 14px;
  }}
  .card h3 {{ margin: 0 0 10px; font-size: 14.5px; display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  .stat-card {{
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }}
  .stat-card .big {{ font-size: 28px; font-weight: 800; color: var(--accent); margin: 4px 0; }}
  .pipe {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px;
  }}
  .pipe-step {{
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 11px; font-size: 12px; font-weight: 600;
  }}
  .pipe-step span {{ display: block; font-size: 10.5px; font-weight: 400; color: var(--muted); }}
  .arrow {{ color: var(--accent); font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; }}
  th, td {{ text-align: left; padding: 7.5px 8px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  tr.clickable {{ cursor: pointer; }}
  tr.clickable:hover td {{ background: rgba(56,189,248,0.08); }}
  tr.selected td {{ background: rgba(56,189,248,0.16); }}
  .mode-badge {{
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px;
    font-weight: 800; letter-spacing: 0.05em; vertical-align: middle;
  }}
  .mode-demo {{ background: rgba(245,158,11,0.2); border: 1px solid rgba(245,158,11,0.55); color: #fde68a; }}
  .mode-real {{ background: rgba(34,197,94,0.2); border: 1px solid rgba(34,197,94,0.55); color: #86efac; }}
  .summary-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; margin-bottom: 14px;
  }}
  .summary-card p {{ margin: 0 0 10px; font-size: 13px; line-height: 1.6; color: var(--text); }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 700;
  }}
  .b-high {{ background: rgba(239,68,68,0.2); color: #fca5a5; }}
  .b-med {{ background: rgba(245,158,11,0.2); color: #fcd34d; }}
  .b-low {{ background: rgba(148,163,184,0.2); color: #cbd5e1; }}
  .b-ok {{ background: rgba(34,197,94,0.2); color: #86efac; }}
  .rec {{
    border: 1px solid var(--border); border-left: 4px solid var(--accent);
    background: var(--panel-2); border-radius: 8px; padding: 12px 14px; margin-bottom: 10px;
  }}
  .rec.High {{ border-left-color: var(--danger); }}
  .rec.Medium {{ border-left-color: var(--warn); }}
  .rec.Low {{ border-left-color: var(--muted); }}
  .rec .top {{ display: flex; justify-content: space-between; gap: 10px; align-items: center; flex-wrap: wrap; }}
  .rec p {{ margin: 6px 0 8px; color: var(--muted); font-size: 12.5px; }}
  .replay-wrap {{
    background: #060b14; border: 1px solid var(--border); border-radius: 12px; padding: 12px; margin-bottom: 14px;
  }}
  .replay-ctrls {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-top: 10px; font-size: 12.5px;
  }}
  .replay-ctrls input[type=range] {{ flex: 1; min-width: 160px; accent-color: var(--accent); }}
  .replay-hud {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
    gap: 8px; margin-top: 10px;
  }}
  .hud-box {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 11px; color: var(--muted);
  }}
  .hud-box strong {{ display: block; font-size: 15px; color: #f8fafc; margin-top: 1px; }}
  .tooltip {{
    position: fixed; pointer-events: none; background: #020617; border: 1px solid var(--accent);
    color: #e2e8f0; padding: 7px 10px; border-radius: 8px; font-size: 12px; display: none; z-index: 60;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5);
  }}
  .hidden {{ display: none !important; }}
  select.lbl-sel {{
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 3px 6px; font-size: 11.5px;
  }}
  .scroll-x {{ overflow-x: auto; }}
  .muted {{ color: var(--muted); font-size: 12.5px; }}
  .file-label {{
    display: inline-block; width: 100%; text-align: center; padding: 7px 10px;
    border: 1px dashed var(--border); border-radius: 8px; cursor: pointer;
    font-size: 12px; color: var(--accent); background: var(--panel-2);
  }}
  .file-label:hover {{ border-color: var(--accent); }}
  code {{ background: rgba(148,163,184,0.14); padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  a.ext {{ color: var(--accent); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>🚸 SafeCross AI <span id="dataBadge" class="mode-badge mode-demo">SYNTHETIC DEMO</span></h1>
    <p>Not a map of where people died, but a ranked list of where they will, unless something changes.</p>
  </div>
  <div class="hdr-actions">
    <a class="btn" href="junction_map.svg" target="_blank">SVG Map</a>
    <a class="btn btn-primary" href="authority_report.html" target="_blank">Printable Authority Report (HTML)</a>
    <button class="btn" id="btnExportLabels">Export Labelled CSV</button>
  </div>
</header>

<div class="layout">
  <div id="synthBanner" class="banner hidden">
    <strong>SYNTHETIC DEMO · Demo data (synthetic):</strong> Pre-loaded sample junction data for demonstration only. Upload your own <code>events.csv</code> in the sidebar to inspect real CCTV footage — never cite sample numbers as real-world results.
  </div>

  <aside>
    <h2>Interactive Filters</h2>
    <div class="ctrl">
      <label><span>TTC Threshold</span><strong id="lblTtc">2.0 s</strong></label>
      <input type="range" id="rngTtc" min="0.4" max="4.0" step="0.1" value="2.0" />
    </div>
    <div class="ctrl">
      <label><span>Distance Threshold</span><strong id="lblDist">8.0 m</strong></label>
      <input type="range" id="rngDist" min="2.0" max="15.0" step="0.5" value="8.0" />
    </div>
    <div class="ctrl">
      <label><span>CPA Threshold</span><strong id="lblCpa">1.5 m</strong></label>
      <input type="range" id="rngCpa" min="0.5" max="4.0" step="0.1" value="1.5" />
    </div>
    <div class="ctrl">
      <label><span>Time of Day</span></label>
      <div class="chips" id="todChips">
        <span class="chip active" data-tod="all">All</span>
        <span class="chip" data-tod="day">Day</span>
        <span class="chip" data-tod="night">Night</span>
      </div>
    </div>
    <div class="ctrl">
      <label><span>Vehicle Types</span></label>
      <div class="chips" id="vehChips"></div>
    </div>
    <div class="ctrl" style="border-top:1px solid var(--border);padding-top:12px;">
      <label class="file-label">
        Load custom events.csv
        <input type="file" id="csvUpload" accept=".csv" style="display:none;" />
      </label>
    </div>
    <div class="muted" style="border-top:1px solid var(--border);padding-top:10px;font-size:11.5px;line-height:1.5;">
      <strong>Active Run:</strong><br/>
      <span id="runMeta">—</span>
    </div>
  </aside>

  <main>
    <div class="summary-card">
      <p>
        <strong>Problem:</strong> Road safety is measured only after crashes happen, leaving daily pedestrian near-misses invisible.<br/>
        <strong>Solution:</strong> SafeCross AI analyses existing CCTV footage using TTC, CPA, DRAC, and PET to flag and replay risky interactions.<br/>
        <strong>Result:</strong> Authorities get a ranked list of dangerous zones per 100 crossings with evidence-backed infrastructure fix suggestions.
      </p>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary" onclick="jumpToSection('events')">Live replay</button>
        <button class="btn" onclick="jumpToSection('hotspots')">Hotspots</button>
        <button class="btn" onclick="jumpToSection('recs')">Fixes</button>
        <span id="demoSmallLabel" class="mode-badge mode-demo" style="align-self:center;">Demo data (synthetic)</span>
      </div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="lbl">Flagged Near-Misses</div><div class="val" id="kTotal">0</div><div class="sub" id="kTotalSub"></div></div>
      <div class="kpi"><div class="lbl">Highest-Risk Zone</div><div class="val" id="kWorst">—</div><div class="sub" id="kWorstSub"></div></div>
      <div class="kpi"><div class="lbl">Median Min TTC</div><div class="val" id="kTtc">—</div><div class="sub">lower = more urgent</div></div>
      <div class="kpi"><div class="lbl">Peak DRAC</div><div class="val" id="kDrac">—</div><div class="sub">hard brake ≈ 3.35 m/s²</div></div>
      <div class="kpi"><div class="lbl">Peak Hour</div><div class="val" id="kHour">—</div><div class="sub" id="kEvasiveSub"></div></div>
    </div>

    <div class="tabs">
      <button class="tab active" data-tab="overview">Overview &amp; Pipeline</button>
      <button class="tab" data-tab="hotspots">Hotspots &amp; Heatmap</button>
      <button class="tab" data-tab="events">Events &amp; Live Replay</button>
      <button class="tab" data-tab="recs">Recommendations</button>
      <button class="tab" data-tab="validation">Validation &amp; Sweep</button>
      <button class="tab" data-tab="method">Method, Ethics &amp; Roadmap</button>
    </div>

    <!-- TAB 1: OVERVIEW -->
    <section id="tab-overview">
      <div class="grid-3">
        <div class="stat-card">
          <div class="muted">INDIA · MoRTH 2023</div>
          <div class="big">20.4%</div>
          <div class="muted"><strong>35,221 pedestrian deaths</strong> out of 1,72,890 total road fatalities (2022: 32,825 / 19.5%). <a class="ext" href="https://morth.nic.in/sites/default/files/Road-Accident-in-India-2023-Publications.pdf" target="_blank" rel="noopener">MoRTH 2023 PDF ↗</a></div>
        </div>
        <div class="stat-card">
          <div class="muted">GLOBAL · WHO 2023</div>
          <div class="big">23%</div>
          <div class="muted">Pedestrians account for <strong>~274,000 deaths</strong> of the 1.19M annual road fatalities worldwide. <a class="ext" href="https://www.who.int/publications/i/item/9789240086517" target="_blank" rel="noopener">WHO Report ↗</a></div>
        </div>
        <div class="stat-card">
          <div class="muted">CORE PARADIGM SHIFT</div>
          <div class="big">Proactive</div>
          <div class="muted">Existing CCTV + surrogate safety measures (<strong>TTC, CPA, DRAC, PET</strong>) rank dangerous crossings <em>before</em> a crash occurs.</div>
        </div>
      </div>

      <div class="card" style="margin-top:14px;">
        <h3>End-to-End Architecture Pipeline</h3>
        <div class="pipe">
          <div class="pipe-step">1. Video<span>Fixed CCTV</span></div><span class="arrow">→</span>
          <div class="pipe-step">2. YOLOv8<span>detect_track.py</span></div><span class="arrow">→</span>
          <div class="pipe-step">3. ByteTrack<span>+ Rider Filter</span></div><span class="arrow">→</span>
          <div class="pipe-step">4. Homography<span>calibrate.py</span></div><span class="arrow">→</span>
          <div class="pipe-step">5. Zones &amp; ROI<span>zones.py</span></div><span class="arrow">→</span>
          <div class="pipe-step">6. TTC/CPA/DRAC<span>ttc.py</span></div><span class="arrow">→</span>
          <div class="pipe-step">7. Event Store<span>events.py</span></div><span class="arrow">→</span>
          <div class="pipe-step">8. Scoring<span>scoring.py</span></div><span class="arrow">→</span>
          <div class="pipe-step">9. Rules &amp; Brief<span>recommend / report</span></div>
        </div>
      </div>

      <div class="card">
        <h3>Why SafeCross AI Is Different</h3>
        <div class="scroll-x">
          <table>
            <thead><tr><th>Typical road-safety project</th><th>SafeCross AI</th></tr></thead>
            <tbody>
              <tr><td>Reacts after crashes and fatalities</td><td>Acts on near-misses, <strong>before</strong> a crash</td></tr>
              <tr><td>Requires new hardware or roadside sensors</td><td>Runs on existing CCTV footage (one-time calibration per view)</td></tr>
              <tr><td>Outputs a vague "risk score"</td><td>Outputs a <strong>ranked fix list with evidence clips &amp; replays</strong></td></tr>
              <tr><td>Black-box model</td><td><strong>Explainable:</strong> every event exposes TTC, distance, CPA, DRAC, PET &amp; formula</td></tr>
              <tr><td>Generic traffic analytics</td><td><strong>Pedestrian-focused</strong> with exposure normalization per 100 crossings</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h3>Top Priority Hotspots Snapshot</h3>
        <div id="overviewTopHotspots" class="grid-3"></div>
      </div>
    </section>

    <!-- TAB 2: HOTSPOTS & HEATMAP -->
    <section id="tab-hotspots" class="hidden">
      <div class="grid-2">
        <div class="card">
          <h3>Ranked Hotspots (Raw Score + Exposure Rate)</h3>
          <div class="scroll-x">
            <table>
              <thead>
                <tr><th>Rank</th><th>Zone</th><th>Events</th><th>Score</th><th>Med TTC</th><th>Med Speed</th><th>Crossings</th><th>/100 Cross.</th></tr>
              </thead>
              <tbody id="hotspotBody"></tbody>
            </table>
          </div>
        </div>
        <div class="card">
          <h3>Top-Down Conflict Heatmap (Hover Points · Click to Replay)</h3>
          <svg id="mapSvg" viewBox="0 0 640 390" style="width:100%;background:#060c18;border-radius:10px;border:1px solid var(--border);"></svg>
        </div>
      </div>
      <div class="grid-3">
        <div class="card">
          <h3>Conflicts by Vehicle Class</h3>
          <div id="vehBars"></div>
        </div>
        <div class="card">
          <h3>Minimum TTC Histogram (s)</h3>
          <div id="ttcHist"></div>
        </div>
        <div class="card">
          <h3>Hourly Distribution (Day vs Night)</h3>
          <div id="hourBars"></div>
        </div>
      </div>
    </section>

    <!-- TAB 3: EVENTS & LIVE REPLAY -->
    <section id="tab-events" class="hidden">
      <div class="card">
        <h3>
          <span id="replayTitle">Live Near-Miss Trajectory Replay</span>
          <span class="badge b-ok" id="replaySourceBadge">Real Track Replay</span>
        </h3>
        <div class="replay-wrap">
          <canvas id="replayCanvas" width="900" height="390" style="width:100%;height:auto;border-radius:8px;display:block;background:#0a1222;"></canvas>
          <div class="replay-ctrls">
            <button class="btn btn-primary" id="btnPlayPause">⏸ Pause</button>
            <button class="btn" id="btnJumpMin">Jump to Min TTC</button>
            <input type="range" id="replayScrub" min="0" max="100" value="0" />
            <span id="replayTime">0.00 s</span>
            <select class="lbl-sel" id="replaySpeed">
              <option value="0.25">0.25×</option>
              <option value="0.5" selected>0.5×</option>
              <option value="1">1×</option>
            </select>
          </div>
          <div class="replay-hud">
            <div class="hud-box">Current TTC<strong id="hudTtc">—</strong></div>
            <div class="hud-box">Edge/Center Dist<strong id="hudDist">—</strong></div>
            <div class="hud-box">Predicted CPA<strong id="hudCpa">—</strong></div>
            <div class="hud-box">Vehicle Speed<strong id="hudVspd">—</strong></div>
            <div class="hud-box">Ped Speed<strong id="hudPspd">—</strong></div>
            <div class="hud-box">DRAC<strong id="hudDrac">—</strong></div>
          </div>
        </div>

        <h3 style="margin-top:8px;">Event Log (Click any row to replay · Label directly in browser)</h3>
        <div class="scroll-x">
          <table>
            <thead>
              <tr><th>#</th><th>Time</th><th>Zone</th><th>Vehicle</th><th>TTC</th><th>Dist</th><th>CPA</th><th>DRAC</th><th>PET</th><th>Speed</th><th>Flags</th><th>Label</th></tr>
            </thead>
            <tbody id="eventBody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 4: RECOMMENDATIONS -->
    <section id="tab-recs" class="hidden">
      <div class="card">
        <h3>Evidence-Backed Infrastructure &amp; Enforcement Suggestions</h3>
        <p class="muted" style="margin-top:-4px;">Uses cautious wording ("suggested, based on N events"). Click <strong>Watch Worst Event Replay</strong> to verify the underlying interaction visually.</p>
        <div id="recList"></div>
      </div>
    </section>

    <!-- TAB 5: VALIDATION & SWEEP -->
    <section id="tab-validation" class="hidden">
      <div class="card">
        <h3>Top-Zone Sensitivity Stability Check</h3>
        <p class="muted" style="margin-top:-4px;">Tests whether the #1 hotspot stays on top when TTC shifts ±0.25 s around your current slider.</p>
        <table>
          <thead><tr><th>TTC Threshold</th><th>Events Retained</th><th>#1 Zone</th><th>Full Ranking</th></tr></thead>
          <tbody id="sensBody"></tbody>
        </table>
      </div>
      <div class="grid-2">
        <div class="card">
          <h3>Manual Review Summary (From Browser Labels)</h3>
          <div id="valSummary" class="muted"></div>
          <div style="margin-top:10px;">
            <button class="btn" id="btnAutoHint">Clear Saved Labels</button>
          </div>
        </div>
        <div class="card">
          <h3>Filter Ablation (Precision Gain)</h3>
          <table>
            <thead><tr><th>Filter Stage</th><th>Flagged</th><th>TP</th><th>FP</th><th>Precision</th></tr></thead>
            <tbody id="ablationBody"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h3>Threshold Sweep (TTC × Distance on Labelled Events)</h3>
        <div class="scroll-x">
          <table>
            <thead><tr><th>TTC Thr</th><th>Dist Thr</th><th>Flagged</th><th>TP</th><th>FP</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
            <tbody id="sweepBody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 6: METHOD, ETHICS & ROADMAP -->
    <section id="tab-method" class="hidden">
      <div class="grid-2">
        <div class="card">
          <h3>Transparent Core Formulas</h3>
          <div style="font-size:12.8px;line-height:1.7;">
            <p><strong>Homography (px → m):</strong> <code>[x', y', w']ᵀ = H · [u, v, 1]ᵀ</code>, <code>(X, Y) = (x'/w', y'/w')</code> at bottom-center ground contacts.</p>
            <p><strong>Velocity (FPS-independent):</strong> Linear regression slope over a <code>0.5 s</code> time window (supports moving avg &amp; Savitzky-Golay).</p>
            <p><strong>Closing speed &amp; edge-to-edge TTC:</strong> <code>c = −(p · v) / |p|</code>, <code>TTC = max(|p| − (r_ped + r_veh), 0) / c</code> when <code>c &gt; 0.1 m/s</code>.</p>
            <p><strong>CPA:</strong> <code>t* = −(p · v) / |v|²</code>, <code>d_cpa = |p + v · t*|</code> (valid for <code>t* &gt; 0</code>).</p>
            <p><strong>DRAC &amp; PET:</strong> <code>DRAC = c² / (2 · max(gap, 0.25))</code>; <code>PET</code> = min time gap sharing a conflict region.</p>
            <p><strong>Severity &amp; Zone Score:</strong> <code>0.6·max(0,1−TTC/TTC_thr) + 0.4·max(0,1−dist/dist_thr)</code>, weighted by vehicle class and night factor (<code>1.2</code> for 18:00–06:00).</p>
            <p><strong>Exposure Rate:</strong> <code>(events / unique_ped_tracks_in_zone) × 100</code>.</p>
          </div>
        </div>
        <div class="card">
          <h3>Limitations, Privacy &amp; Ethics</h3>
          <ul style="font-size:12.8px;line-height:1.65;color:var(--muted);margin:0;padding-left:18px;">
            <li><strong>Approximate calibration:</strong> Single-camera homography assumes a flat ground plane; error grows far from clicked points.</li>
            <li><strong>Rider-overlap rule:</strong> Simple box-overlap test can occasionally misclassify a pedestrian standing right next to a parked bike.</li>
            <li><strong>Not for enforcement:</strong> Prototype only — <strong>must not be used to issue fines.</strong></li>
            <li><strong>Not a statistical crash predictor:</strong> Flags risky near-misses; crash correlation needs long-term records.</li>
            <li><strong>Privacy by design:</strong> No face recognition, plate OCR, or ReID embeddings. Head/plate Gaussian blur on clips is a <strong>crude prototype method</strong>.</li>
          </ul>
        </div>
      </div>
      <div class="grid-2">
        <div class="card">
          <h3>Roadmap</h3>
          <ul style="font-size:12.8px;line-height:1.7;color:var(--text);margin:0;padding-left:18px;">
            <li>Live RTSP camera stream ingestion</li>
            <li>Automated lane-marking / map-assisted calibration</li>
            <li>Night &amp; rain robustness evaluation</li>
            <li>Cyclist &amp; Indian two-wheeler conflict profiling</li>
            <li>Long-term validation against official crash records</li>
            <li>Signed multi-junction municipal PDF reports</li>
          </ul>
        </div>
        <div class="card">
          <h3>Credits, Stack &amp; Licenses</h3>
          <ul style="font-size:12.8px;line-height:1.7;color:var(--muted);margin:0;padding-left:18px;">
            <li><strong>Code license:</strong> MIT (<code>LICENSE</code>)</li>
            <li><strong>Detector:</strong> Ultralytics YOLOv8 (AGPL-3.0; check enterprise terms before commercial use)</li>
            <li><strong>Libraries:</strong> OpenCV, NumPy, SciPy, Shapely, pandas, Plotly, Folium, Streamlit, pytest</li>
            <li><strong>Stats:</strong> MoRTH <em>Road Accidents in India 2023</em> · WHO <em>Global Status Report on Road Safety 2023</em></li>
          </ul>
        </div>
      </div>
    </section>
  </main>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const APP = {data_json};
const cfg = APP.config;
const nm = cfg.near_miss || {{}};
const sc = cfg.scoring || {{}};
const recCfg = cfg.recommendation || {{}};
const replays = APP.replays || {{}};

function normalizeEvents(arr) {{
  return arr.map(e => ({{
    ...e,
    event_id: Number(e.event_id),
    min_ttc: Number(e.min_ttc),
    min_dist: Number(e.min_dist),
    d_cpa: Number(e.d_cpa || 0),
    max_drac: Number(e.max_drac || 0),
    pet_s: e.pet_s === "" || e.pet_s == null ? null : Number(e.pet_s),
    veh_speed_kmh: Number(e.veh_speed_kmh || 0),
    x_m: Number(e.x_m || 0),
    y_m: Number(e.y_m || 0),
    hard_braking: String(e.hard_braking).toLowerCase() === "true",
    ped_evasive_reversal: String(e.ped_evasive_reversal).toLowerCase() === "true",
    evasive_action: String(e.evasive_action).toLowerCase() === "true",
    turning: String(e.turning).toLowerCase() === "true",
    outside_crossing: String(e.outside_crossing).toLowerCase() === "true",
    is_synthetic: String(e.is_synthetic).toLowerCase() === "true",
  }}));
}}

let rawEvents = normalizeEvents(APP.events);
const exposureMap = {{}};
APP.exposure.forEach(r => {{
  exposureMap[r.zone] = (exposureMap[r.zone] || 0) + Number(r.pedestrian_crossings || 0);
}});

const LABEL_KEY = "safecross_labels_v2";
let savedLabels = JSON.parse(localStorage.getItem(LABEL_KEY) || "{{}}");

let activeVehs = new Set();
let todMode = "all";
let currentScored = [];
let selectedEventId = null;

// Replay animation state
let replayFrames = [];
let replayIdx = 0;
let replayPlaying = true;
let replayTimer = null;

function initRunMeta() {{
  const s = APP.summary || {{}};
  const isSynth = rawEvents.some(e => e.is_synthetic) || Boolean(s.is_synthetic);
  document.getElementById("runMeta").innerHTML =
    `Source: <code>${{s.video || "loaded CSV"}}</code><br/>` +
    `Tracks: <strong>${{s.num_tracks ?? "—"}}</strong> · Events: <strong>${{rawEvents.length}}</strong><br/>` +
    `Mode: <strong>${{isSynth ? "Demo data (synthetic)" : "REAL RUN"}}</strong>`;
  document.getElementById("synthBanner").classList.toggle("hidden", !isSynth);
  const badge = document.getElementById("dataBadge");
  badge.textContent = isSynth ? "SYNTHETIC DEMO" : "REAL RUN";
  badge.className = "mode-badge " + (isSynth ? "mode-demo" : "mode-real");
  const smallLbl = document.getElementById("demoSmallLabel");
  smallLbl.textContent = isSynth ? "Demo data (synthetic)" : "REAL RUN";
  smallLbl.className = "mode-badge " + (isSynth ? "mode-demo" : "mode-real");
}}

function jumpToSection(tabName) {{
  switchTab(tabName);
  const target = document.getElementById("tab-" + tabName);
  if (target) target.scrollIntoView({{ behavior: "smooth", block: "start" }});
}}

function rebuildVehChips() {{
  const vehSet = [...new Set(rawEvents.map(e => e.veh_class))].sort();
  activeVehs = new Set(vehSet);
  const elWrap = document.getElementById("vehChips");
  elWrap.innerHTML = "";
  vehSet.forEach(v => {{
    const el = document.createElement("span");
    el.className = "chip active";
    el.textContent = v;
    el.onclick = () => {{
      if (activeVehs.has(v) && activeVehs.size > 1) {{ activeVehs.delete(v); el.classList.remove("active"); }}
      else {{ activeVehs.add(v); el.classList.add("active"); }}
      render();
    }};
    elWrap.appendChild(el);
  }});
}}

function switchTab(tabName) {{
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === tabName));
  ["overview", "hotspots", "events", "recs", "validation", "method"].forEach(t => {{
    document.getElementById("tab-" + t).classList.toggle("hidden", t !== tabName);
  }});
  if (tabName === "events") drawReplayFrame();
}}

document.querySelectorAll(".tab").forEach(btn => {{
  btn.onclick = () => switchTab(btn.dataset.tab);
}});
document.querySelectorAll("#todChips .chip").forEach(el => {{
  el.onclick = () => {{
    document.querySelectorAll("#todChips .chip").forEach(c => c.classList.remove("active"));
    el.classList.add("active");
    todMode = el.dataset.tod;
    render();
  }};
}});

const rngTtc = document.getElementById("rngTtc");
const rngDist = document.getElementById("rngDist");
const rngCpa = document.getElementById("rngCpa");
rngTtc.value = nm.ttc_threshold ?? 2.0;
rngDist.value = nm.dist_threshold ?? 8.0;
rngCpa.value = nm.cpa_threshold ?? 1.5;
[rngTtc, rngDist, rngCpa].forEach(r => r.addEventListener("input", render));

function parseHour(ts) {{
  const m = String(ts || "").match(/\\s(\\d{{2}}):/);
  return m ? Number(m[1]) : 12;
}}
function isNight(ts) {{
  const [s, e] = sc.night_hours || [18, 6];
  const h = parseHour(ts);
  return s < e ? (h >= s && h < e) : (h >= s || h < e);
}}
function median(arr) {{
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}}

function scoreAndRank(list, ttcThr, distThr) {{
  const wTtc = sc.ttc_weight ?? 0.6;
  const wDist = sc.dist_weight ?? 0.4;
  const vW = sc.vehicle_weight || {{}};
  const nf = sc.night_factor ?? 1.2;
  const byZone = {{}};
  const scored = list.map(ev => {{
    const sTtc = Math.max(0, Math.min(1, 1 - ev.min_ttc / ttcThr));
    const sDist = Math.max(0, Math.min(1, 1 - ev.min_dist / distThr));
    const sev = wTtc * sTtc + wDist * sDist;
    const night = isNight(ev.wall_time);
    const ws = sev * (vW[ev.veh_class] ?? 0.8) * (night ? nf : 1.0);
    const obj = {{ ...ev, severity: sev, weighted_score: ws, is_night: night }};
    (byZone[ev.zone] = byZone[ev.zone] || []).push(obj);
    return obj;
  }});
  const hotspots = Object.entries(byZone).map(([zone, evs]) => {{
    const crossings = exposureMap[zone] || 0;
    const score = evs.reduce((a, b) => a + b.weighted_score, 0);
    const worst = [...evs].sort((a, b) => a.min_ttc - b.min_ttc)[0];
    return {{
      zone, events: evs.length, zone_score: score,
      median_ttc: median(evs.map(e => e.min_ttc)),
      median_speed: median(evs.map(e => e.veh_speed_kmh)),
      crossings,
      rate: crossings > 0 ? (evs.length / crossings) * 100 : null,
      worst_event_id: worst ? worst.event_id : null,
      evs,
    }};
  }}).sort((a, b) => b.zone_score - a.zone_score);
  return {{ scored, hotspots }};
}}

function buildRecs(hotspots) {{
  const minN = recCfg.min_events_for_rec ?? 5;
  const out = [];
  hotspots.forEach(h => {{
    const n = h.events;
    if (n < minN) {{
      out.push({{ zone: h.zone, prio: "Low", title: "Insufficient evidence for a specific fix", n, worstId: h.worst_event_id, rationale: `Only ${{n}} event(s) observed (minimum ${{minN}} required before recommending interventions).` }});
      return;
    }}
    const medSpd = h.median_speed, medTtc = h.median_ttc;
    const nightN = h.evs.filter(e => e.is_night).length;
    const turnN = h.evs.filter(e => e.turning).length;
    const outN = h.evs.filter(e => e.outside_crossing).length;
    const redN = h.evs.filter(e => String(e.signal_state).toLowerCase() === "red").length;
    const before = out.length;
    if (medSpd > (recCfg.high_speed_kmh ?? 30) && medTtc < (recCfg.low_ttc_s ?? 1.5)) {{
      out.push({{ zone: h.zone, prio: "High", title: "Suggested: Raised crossing / speed breaker & advance warning signage", n, worstId: h.worst_event_id, rationale: `Based on ${{n}} events: median speed ${{medSpd.toFixed(1)}} km/h and median TTC ${{medTtc.toFixed(2)}} s.` }});
    }}
    if (nightN / n > (recCfg.night_share_threshold ?? 0.5)) {{
      out.push({{ zone: h.zone, prio: nightN / n >= 0.7 ? "High" : "Medium", title: "Suggested: Improve street & crossing lighting", n: nightN, worstId: h.worst_event_id, rationale: `Based on ${{n}} events: ${{nightN}}/${{n}} (${{(nightN/n*100).toFixed(0)}}%) occurred during dark hours (18:00–06:00).` }});
    }}
    if (turnN / n > (recCfg.turning_share_threshold ?? 0.4)) {{
      out.push({{ zone: h.zone, prio: "High", title: "Suggested: Protected turn phase / turn-conflict signage", n: turnN, worstId: h.worst_event_id, rationale: `Based on ${{n}} events: ${{turnN}}/${{n}} (${{(turnN/n*100).toFixed(0)}}%) involved turning vehicles.` }});
    }}
    if (outN / n > (recCfg.outside_crossing_share_threshold ?? 0.4)) {{
      out.push({{ zone: h.zone, prio: "Medium", title: "Suggested: Relocate, widen, or extend marked crossing", n: outN, worstId: h.worst_event_id, rationale: `Based on ${{n}} events: ${{outN}}/${{n}} (${{(outN/n*100).toFixed(0)}}%) occurred outside marked crossings.` }});
    }}
    if (redN / n > (recCfg.red_signal_share_threshold ?? 0.3)) {{
      out.push({{ zone: h.zone, prio: "High", title: "Suggested: Signal timing / red-light enforcement review", n: redN, worstId: h.worst_event_id, rationale: `Based on ${{n}} events: ${{redN}}/${{n}} occurred during a red signal.` }});
    }}
    if (out.length === before) {{
      out.push({{ zone: h.zone, prio: "Medium", title: "Suggested: Manual junction audit (sightlines & curb geometry)", n, worstId: h.worst_event_id, rationale: `Based on ${{n}} events (median speed ${{medSpd.toFixed(1)}} km/h, median TTC ${{medTtc.toFixed(2)}} s), no single rule dominated.` }});
    }}
  }});
  return out;
}}

function renderSvg(events, ttcThr) {{
  const svg = document.getElementById("mapSvg");
  const W = 640, H = 390, pad = 28;
  const zones = cfg.zones || {{}};
  const marked = new Set(cfg.marked_crossings || []);
  const roi = cfg.roi_m || [[-6, -4], [16, -4], [16, 12], [-6, 12]];
  let xs = roi.map(p => p[0]), ys = roi.map(p => p[1]);
  Object.values(zones).forEach(poly => poly.forEach(p => {{ xs.push(p[0]); ys.push(p[1]); }}));
  events.forEach(e => {{ xs.push(e.x_m); ys.push(e.y_m); }});
  const xMin = Math.min(...xs) - 1, xMax = Math.max(...xs) + 1;
  const yMin = Math.min(...ys) - 1, yMax = Math.max(...ys) + 1;
  const scale = Math.min((W - 2*pad) / Math.max(1, xMax - xMin), (H - 2*pad) / Math.max(1, yMax - yMin));
  const ox = (W - (xMax - xMin) * scale) / 2, oy = (H - (yMax - yMin) * scale) / 2;
  const tx = x => ox + (x - xMin) * scale;
  const ty = y => H - (oy + (y - yMin) * scale);
  const NS = "http://www.w3.org/2000/svg";
  svg.innerHTML = `<defs><radialGradient id="heatGrad"><stop offset="0%" stop-color="#ef4444" stop-opacity="0.48"/><stop offset="55%" stop-color="#f59e0b" stop-opacity="0.18"/><stop offset="100%" stop-color="#ef4444" stop-opacity="0"/></radialGradient></defs>`;
  const mk = (tag, attrs) => {{
    const el = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    return el;
  }};
  for (let gx = Math.floor(xMin); gx <= Math.ceil(xMax); gx += 2) {{
    svg.appendChild(mk("line", {{ x1: tx(gx), y1: pad, x2: tx(gx), y2: H-pad, stroke: "#132033", "stroke-width": 1 }}));
  }}
  for (let gy = Math.floor(yMin); gy <= Math.ceil(yMax); gy += 2) {{
    svg.appendChild(mk("line", {{ x1: pad, y1: ty(gy), x2: W-pad, y2: ty(gy), stroke: "#132033", "stroke-width": 1 }}));
  }}
  // Road background
  if ((cfg.road_polygon || []).length >= 3) {{
    svg.appendChild(mk("polygon", {{
      points: cfg.road_polygon.map(p => `${{tx(p[0]).toFixed(1)}},${{ty(p[1]).toFixed(1)}}`).join(" "),
      fill: "rgba(30,41,59,0.55)", stroke: "#334155", "stroke-width": 1
    }}));
  }}
  // Zones + zebra stripes for marked crossings
  Object.entries(zones).forEach(([name, poly]) => {{
    const pts = poly.map(p => `${{tx(p[0]).toFixed(1)}},${{ty(p[1]).toFixed(1)}}`).join(" ");
    const cx = poly.reduce((a, p) => a + tx(p[0]), 0) / poly.length;
    const cy = poly.reduce((a, p) => a + ty(p[1]), 0) / poly.length;
    svg.appendChild(mk("polygon", {{
      points: pts,
      fill: marked.has(name) ? "rgba(56,189,248,0.14)" : "rgba(148,163,184,0.06)",
      stroke: marked.has(name) ? "#38bdf8" : "#64748b",
      "stroke-width": 1.8, "stroke-dasharray": "5,4"
    }}));
    const lbl = mk("text", {{ x: cx, y: cy - 2, "text-anchor": "middle", fill: "#cbd5e1", "font-size": 10.5, "font-weight": 600 }});
    lbl.textContent = name;
    svg.appendChild(lbl);
  }});
  // Heatmap glow circles
  events.forEach(ev => {{
    svg.appendChild(mk("circle", {{ cx: tx(ev.x_m), cy: ty(ev.y_m), r: 34, fill: "url(#heatGrad)" }}));
  }});
  const tip = document.getElementById("tooltip");
  events.forEach(ev => {{
    const col = ev.min_ttc < 0.75 ? "#ef4444" : (ev.min_ttc < 1.25 ? "#f97316" : (ev.min_ttc < ttcThr ? "#eab308" : "#22c55e"));
    const c = mk("circle", {{
      cx: tx(ev.x_m), cy: ty(ev.y_m), r: 6.5, fill: col, "fill-opacity": 0.95,
      stroke: "#fff", "stroke-width": 1.2, style: "cursor:pointer"
    }});
    c.addEventListener("mousemove", e => {{
      tip.style.display = "block";
      tip.style.left = (e.clientX + 12) + "px";
      tip.style.top = (e.clientY + 12) + "px";
      tip.innerHTML = `<strong>Event #${{ev.event_id}}</strong> · ${{ev.zone}}<br>${{ev.veh_class}} · TTC ${{ev.min_ttc.toFixed(2)}}s · Dist ${{ev.min_dist.toFixed(2)}}m<br><em>Click to replay trajectory</em>`;
    }});
    c.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
    c.addEventListener("click", () => {{ selectReplayEvent(ev.event_id, true); }});
    svg.appendChild(c);
  }});
}}

// ---------- LIVE CANVAS TRAJECTORY REPLAY ----------
function selectReplayEvent(eventId, jumpTab = false) {{
  selectedEventId = Number(eventId);
  replayFrames = replays[String(selectedEventId)] || [];
  replayIdx = 0;
  const scrub = document.getElementById("replayScrub");
  scrub.max = Math.max(0, replayFrames.length - 1);
  scrub.value = 0;
  const ev = currentScored.find(e => e.event_id === selectedEventId) || rawEvents.find(e => e.event_id === selectedEventId);
  document.getElementById("replayTitle").textContent = ev
    ? `Replay — Event #${{ev.event_id}} · ${{ev.zone}} (${{ev.veh_class}} vs ped #${{ev.ped_id}})`
    : "Live Near-Miss Trajectory Replay";
  document.getElementById("replaySourceBadge").textContent = replayFrames.length ? `${{replayFrames.length}} Track Frames` : "No Track Data";
  if (jumpTab) switchTab("events");
  highlightSelectedRow();
  drawReplayFrame();
}}

function highlightSelectedRow() {{
  document.querySelectorAll("#eventBody tr").forEach(tr => {{
    tr.classList.toggle("selected", Number(tr.dataset.id) === selectedEventId);
  }});
}}

function drawReplayFrame() {{
  const canvas = document.getElementById("replayCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0a1222";
  ctx.fillRect(0, 0, W, H);

  // World bounds centered on ROI
  const xMin = -15, xMax = 17, yMin = -2, yMax = 12;
  const pad = 28;
  const scale = Math.min((W - 2*pad) / (xMax - xMin), (H - 2*pad) / (yMax - yMin));
  const ox = (W - (xMax - xMin) * scale) / 2, oy = (H - (yMax - yMin) * scale) / 2;
  const tx = x => ox + (x - xMin) * scale;
  const ty = y => H - (oy + (y - yMin) * scale);

  // Grid
  ctx.strokeStyle = "#16233a";
  ctx.lineWidth = 1;
  for (let gx = xMin; gx <= xMax; gx += 2) {{
    ctx.beginPath(); ctx.moveTo(tx(gx), pad); ctx.lineTo(tx(gx), H - pad); ctx.stroke();
  }}
  for (let gy = yMin; gy <= yMax; gy += 2) {{
    ctx.beginPath(); ctx.moveTo(pad, ty(gy)); ctx.lineTo(W - pad, ty(gy)); ctx.stroke();
  }}

  // Road surface
  ctx.fillStyle = "#1a2436";
  ctx.fillRect(tx(-15), ty(11), (32) * scale, (13) * scale);
  // Dashed lane divider
  ctx.save();
  ctx.strokeStyle = "rgba(226,232,240,0.35)";
  ctx.setLineDash([12, 10]);
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(tx(-15), ty(4.5)); ctx.lineTo(tx(17), ty(4.5)); ctx.stroke();
  ctx.restore();

  // Zones & zebra crossings
  const marked = new Set(cfg.marked_crossings || []);
  Object.entries(cfg.zones || {{}}).forEach(([name, poly]) => {{
    ctx.save();
    ctx.beginPath();
    poly.forEach((p, idx) => idx === 0 ? ctx.moveTo(tx(p[0]), ty(p[1])) : ctx.lineTo(tx(p[0]), ty(p[1])));
    ctx.closePath();
    ctx.fillStyle = marked.has(name) ? "rgba(56,189,248,0.12)" : "rgba(148,163,184,0.06)";
    ctx.fill();
    ctx.strokeStyle = marked.has(name) ? "#38bdf8" : "#64748b";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.restore();
    if (marked.has(name)) {{
      const minX = Math.min(...poly.map(p => p[0])), maxX = Math.max(...poly.map(p => p[0]));
      const minY = Math.min(...poly.map(p => p[1])), maxY = Math.max(...poly.map(p => p[1]));
      ctx.fillStyle = "rgba(255,255,255,0.22)";
      for (let sx = minX + 0.35; sx < maxX - 0.35; sx += 0.9) {{
        ctx.fillRect(tx(sx), ty(maxY - 0.15), 0.42 * scale, (maxY - minY - 0.3) * scale);
      }}
    }}
    const cx = poly.reduce((a, p) => a + tx(p[0]), 0) / poly.length;
    const cy = poly.reduce((a, p) => a + ty(p[1]), 0) / poly.length;
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "600 11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(name, cx, cy - 6);
  }});

  if (!replayFrames.length) {{
    ctx.fillStyle = "#94a3b8";
    ctx.font = "15px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Select an event row below to replay its trajectory.", W / 2, H / 2);
    return;
  }}

  const f = replayFrames[Math.min(replayIdx, replayFrames.length - 1)];
  const ev = rawEvents.find(e => e.event_id === selectedEventId) || {{ veh_class: "car" }};
  document.getElementById("replayScrub").value = replayIdx;
  document.getElementById("replayTime").textContent = `${{f.t.toFixed(2)}} s`;
  document.getElementById("hudTtc").textContent = f.ttc != null ? `${{f.ttc.toFixed(2)}} s` : "∞";
  document.getElementById("hudDist").textContent = `${{f.dist.toFixed(2)}} m`;
  document.getElementById("hudCpa").textContent = `${{f.cpa.toFixed(2)}} m`;
  document.getElementById("hudVspd").textContent = `${{f.vspd.toFixed(1)}} km/h`;
  document.getElementById("hudPspd").textContent = `${{f.pspd.toFixed(2)}} m/s`;
  document.getElementById("hudDrac").textContent = `${{f.drac.toFixed(1)}} m/s²`;

  // Draw historical trails
  ctx.lineWidth = 2;
  ctx.strokeStyle = "rgba(250,204,21,0.55)";
  ctx.beginPath();
  for (let i = 0; i <= replayIdx; i++) {{
    const fr = replayFrames[i];
    i === 0 ? ctx.moveTo(tx(fr.px), ty(fr.py)) : ctx.lineTo(tx(fr.px), ty(fr.py));
  }}
  ctx.stroke();

  ctx.strokeStyle = "rgba(248,113,113,0.55)";
  ctx.beginPath();
  for (let i = 0; i <= replayIdx; i++) {{
    const fr = replayFrames[i];
    i === 0 ? ctx.moveTo(tx(fr.vx), ty(fr.vy)) : ctx.lineTo(tx(fr.vx), ty(fr.vy));
  }}
  ctx.stroke();

  // Conflict line between pedestrian and vehicle
  const isDanger = f.ttc != null && f.ttc < Number(rngTtc.value) && f.dist < Number(rngDist.value);
  ctx.save();
  ctx.strokeStyle = isDanger ? "#ef4444" : "rgba(148,163,184,0.45)";
  ctx.lineWidth = isDanger ? 3 : 1.5;
  ctx.setLineDash(isDanger ? [] : [5, 5]);
  ctx.beginPath(); ctx.moveTo(tx(f.px), ty(f.py)); ctx.lineTo(tx(f.vx), ty(f.vy)); ctx.stroke();
  ctx.restore();

  // Midpoint TTC label
  const mx = (tx(f.px) + tx(f.vx)) / 2, my = (ty(f.py) + ty(f.vy)) / 2;
  ctx.fillStyle = isDanger ? "#ef4444" : "#334155";
  ctx.fillRect(mx - 42, my - 12, 84, 20);
  ctx.fillStyle = "#fff";
  ctx.font = "700 11px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(f.ttc != null ? `TTC ${{f.ttc.toFixed(2)}}s` : "NO APPROACH", mx, my + 2);

  // Vehicle box oriented by velocity heading
  const vLen = ev.veh_class === "bus" || ev.veh_class === "truck" ? 7.5 : (ev.veh_class === "motorcycle" ? 2.1 : 4.2);
  const vWid = ev.veh_class === "bus" || ev.veh_class === "truck" ? 2.4 : (ev.veh_class === "motorcycle" ? 0.9 : 1.85);
  const ang = Math.atan2(-f.vvy, f.vvx);
  ctx.save();
  ctx.translate(tx(f.vx), ty(f.vy));
  ctx.rotate(ang);
  ctx.fillStyle = isDanger ? "#dc2626" : "#3b82f6";
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.6;
  ctx.fillRect((-vLen / 2) * scale, (-vWid / 2) * scale, vLen * scale, vWid * scale);
  ctx.strokeRect((-vLen / 2) * scale, (-vWid / 2) * scale, vLen * scale, vWid * scale);
  ctx.restore();

  // Pedestrian dot + safety radius ring
  ctx.beginPath();
  ctx.arc(tx(f.px), ty(f.py), 0.65 * scale, 0, Math.PI * 2);
  ctx.fillStyle = isDanger ? "rgba(239,68,68,0.28)" : "rgba(250,204,21,0.2)";
  ctx.fill();
  ctx.beginPath();
  ctx.arc(tx(f.px), ty(f.py), 7.5, 0, Math.PI * 2);
  ctx.fillStyle = "#facc15";
  ctx.strokeStyle = "#0b1120";
  ctx.lineWidth = 2;
  ctx.fill();
  ctx.stroke();

  // On-canvas legend
  ctx.textAlign = "left";
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.fillStyle = "#cbd5e1";
  ctx.fillText(`● Pedestrian   ■ Vehicle (${{ev.veh_class}})   — Conflict Line   Scale: 1 grid cell = 2 m`, 18, H - 10);
}}

function startReplayLoop() {{
  if (replayTimer) clearInterval(replayTimer);
  const spd = Number(document.getElementById("replaySpeed").value);
  const interval = Math.max(25, Math.round(60 / spd));
  replayTimer = setInterval(() => {{
    if (!replayPlaying || !replayFrames.length) return;
    if (document.getElementById("tab-events").classList.contains("hidden")) return;
    replayIdx = (replayIdx + 1) % replayFrames.length;
    drawReplayFrame();
  }}, interval);
}}

document.getElementById("btnPlayPause").onclick = () => {{
  replayPlaying = !replayPlaying;
  document.getElementById("btnPlayPause").textContent = replayPlaying ? "⏸ Pause" : "▶ Play";
}};
document.getElementById("btnJumpMin").onclick = () => {{
  if (!replayFrames.length) return;
  let best = 0, bestT = Infinity;
  replayFrames.forEach((fr, i) => {{ if (fr.ttc != null && fr.ttc < bestT) {{ bestT = fr.ttc; best = i; }} }});
  replayIdx = best;
  replayPlaying = false;
  document.getElementById("btnPlayPause").textContent = "▶ Play";
  drawReplayFrame();
}};
document.getElementById("replayScrub").oninput = e => {{
  replayIdx = Number(e.target.value);
  drawReplayFrame();
}};
document.getElementById("replaySpeed").onchange = startReplayLoop;

function renderBarList(elId, entries, colorCss) {{
  const maxC = Math.max(1, ...entries.map(x => x[1]));
  document.getElementById(elId).innerHTML = entries.map(([lbl, c]) => `
    <div style="display:grid;grid-template-columns:86px 1fr 34px;align-items:center;gap:8px;margin-bottom:7px;font-size:12px;">
      <span class="muted">${{lbl}}</span>
      <div style="background:#0a1222;border-radius:6px;height:13px;overflow:hidden;border:1px solid var(--border);">
        <div style="height:100%;width:${{(c/maxC*100).toFixed(1)}}%;background:${{colorCss}};"></div>
      </div>
      <strong style="text-align:right;">${{c}}</strong>
    </div>`).join("") || '<span class="muted">No events.</span>';
}}

function renderValidation() {{
  const labelled = rawEvents.filter(e => savedLabels[e.event_id] === "true" || savedLabels[e.event_id] === "false");
  const summaryEl = document.getElementById("valSummary");
  if (!labelled.length) {{
    summaryEl.innerHTML = 'No manual labels saved yet. Go to <strong>Events &amp; Live Replay</strong> and mark events as <em>True near-miss</em> or <em>False alarm</em> to compute live Precision, Recall, Ablation, and Threshold Sweep.';
    document.getElementById("ablationBody").innerHTML = '<tr><td colspan="5" class="muted">Label events to populate live ablation.</td></tr>';
    document.getElementById("sweepBody").innerHTML = '<tr><td colspan="8" class="muted">Label events to populate live threshold sweep.</td></tr>';
    return;
  }}
  const tp = labelled.filter(e => savedLabels[e.event_id] === "true").length;
  const fp = labelled.length - tp;
  summaryEl.innerHTML = `<strong>Labelled:</strong> ${{labelled.length}} · <strong>TP:</strong> ${{tp}} · <strong>FP:</strong> ${{fp}} · <strong>Precision:</strong> ${{(tp/labelled.length*100).toFixed(1)}}%`;

  const ttcThr = Number(rngTtc.value), distThr = Number(rngDist.value), cpaThr = Number(rngCpa.value);
  const stages = [
    ["TTC only", e => e.min_ttc < ttcThr],
    ["TTC + Distance", e => e.min_ttc < ttcThr && e.min_dist < distThr],
    ["TTC + Distance + CPA", e => e.min_ttc < ttcThr && e.min_dist < distThr && e.d_cpa < cpaThr],
    ["+ Min Speed (5.4 km/h)", e => e.min_ttc < ttcThr && e.min_dist < distThr && e.d_cpa < cpaThr && e.veh_speed_kmh > 5.4],
  ];
  document.getElementById("ablationBody").innerHTML = stages.map(([name, pred]) => {{
    const f = labelled.filter(pred);
    const t = f.filter(e => savedLabels[e.event_id] === "true").length;
    const p = f.length ? (t / f.length * 100).toFixed(1) + "%" : "—";
    return `<tr><td>${{name}}</td><td>${{f.length}}</td><td>${{t}}</td><td>${{f.length - t}}</td><td>${{p}}</td></tr>`;
  }}).join("");

  const rows = [];
  [1.5, 2.0, 3.0].forEach(tt => {{
    [6.0, 8.0, 10.0].forEach(dt => {{
      const f = labelled.filter(e => e.min_ttc < tt && e.min_dist < dt && e.d_cpa < cpaThr);
      const t = f.filter(e => savedLabels[e.event_id] === "true").length;
      const fpN = f.length - t;
      const prec = f.length ? t / f.length : 0;
      const rec = tp ? t / tp : 0;
      const f1 = (prec + rec) ? 2 * prec * rec / (prec + rec) : 0;
      rows.push(`<tr><td>${{tt.toFixed(1)}}s</td><td>${{dt.toFixed(0)}}m</td><td>${{f.length}}</td><td>${{t}}</td><td>${{fpN}}</td><td>${{(prec*100).toFixed(1)}}%</td><td>${{(rec*100).toFixed(1)}}%</td><td>${{(f1*100).toFixed(1)}}%</td></tr>`);
    }});
  }});
  document.getElementById("sweepBody").innerHTML = rows.join("");
}}

function render() {{
  const ttcThr = Number(rngTtc.value), distThr = Number(rngDist.value), cpaThr = Number(rngCpa.value);
  document.getElementById("lblTtc").textContent = ttcThr.toFixed(1) + " s";
  document.getElementById("lblDist").textContent = distThr.toFixed(1) + " m";
  document.getElementById("lblCpa").textContent = cpaThr.toFixed(1) + " m";

  const filtered = rawEvents.filter(e => {{
    if (!activeVehs.has(e.veh_class)) return false;
    if (!(e.min_ttc < ttcThr && e.min_dist < distThr && e.d_cpa < cpaThr)) return false;
    const night = isNight(e.wall_time);
    if (todMode === "day" && night) return false;
    if (todMode === "night" && !night) return false;
    return true;
  }});

  const {{ scored, hotspots }} = scoreAndRank(filtered, ttcThr, distThr);
  currentScored = scored;
  const evasiveCount = scored.filter(e => e.hard_braking || e.ped_evasive_reversal).length;
  const hoursMap = {{}};
  scored.forEach(e => {{ const h = parseHour(e.wall_time); hoursMap[h] = (hoursMap[h] || 0) + 1; }});
  const topHour = Object.entries(hoursMap).sort((a, b) => b[1] - a[1])[0];

  document.getElementById("kTotal").textContent = scored.length;
  document.getElementById("kTotalSub").textContent = `of ${{rawEvents.length}} total`;
  document.getElementById("kWorst").textContent = hotspots[0] ? hotspots[0].zone : "—";
  document.getElementById("kWorstSub").textContent = hotspots[0] ? `score ${{hotspots[0].zone_score.toFixed(2)}}` : "";
  document.getElementById("kTtc").textContent = scored.length ? median(scored.map(e => e.min_ttc)).toFixed(2) + " s" : "—";
  document.getElementById("kDrac").textContent = scored.length ? Math.max(...scored.map(e => e.max_drac)).toFixed(1) + " m/s²" : "—";
  document.getElementById("kHour").textContent = topHour ? `${{String(topHour[0]).padStart(2, "0")}}:00` : "—";
  document.getElementById("kEvasiveSub").textContent = `${{evasiveCount}} with evasive action`;

  // Overview top hotspot cards
  document.getElementById("overviewTopHotspots").innerHTML = hotspots.slice(0, 3).map((h, idx) => `
    <div class="stat-card">
      <div class="muted">PRIORITY #${{idx + 1}} · ${{h.events}} events</div>
      <div class="big" style="font-size:21px;color:#f8fafc;">${{h.zone}}</div>
      <div class="muted">Score ${{h.zone_score.toFixed(2)}} · Med TTC ${{h.median_ttc.toFixed(2)}}s · ${{h.rate != null ? h.rate.toFixed(1) + " / 100 crossings" : "—"}}</div>
      ${{h.worst_event_id != null ? `<button class="btn" style="margin-top:8px;" onclick="selectReplayEvent(${{h.worst_event_id}}, true)">Replay Worst Event →</button>` : ""}}
    </div>`).join("") || '<span class="muted">No events match filters.</span>';

  // Hotspots table
  document.getElementById("hotspotBody").innerHTML = hotspots.map((h, i) => `
    <tr class="clickable" onclick="if(${{h.worst_event_id}}!=null) selectReplayEvent(${{h.worst_event_id}}, true)">
      <td>#${{i + 1}}</td>
      <td><strong>${{h.zone}}</strong></td>
      <td>${{h.events}}</td>
      <td>${{h.zone_score.toFixed(2)}}</td>
      <td>${{h.median_ttc.toFixed(2)}} s</td>
      <td>${{h.median_speed.toFixed(1)}} km/h</td>
      <td>${{h.crossings}}</td>
      <td>${{h.rate != null ? h.rate.toFixed(1) : "—"}}</td>
    </tr>`).join("") || '<tr><td colspan="8" class="muted">No events match filters.</td></tr>';

  renderSvg(scored, ttcThr);

  // Charts
  const vCounts = {{}};
  scored.forEach(e => {{ vCounts[e.veh_class] = (vCounts[e.veh_class] || 0) + 1; }});
  renderBarList("vehBars", Object.entries(vCounts).sort((a, b) => b[1] - a[1]), "#0284c7");

  const bins = 6, counts = Array(bins).fill(0);
  scored.forEach(e => {{
    const idx = Math.min(bins - 1, Math.max(0, Math.floor((e.min_ttc / Math.max(0.1, ttcThr)) * bins)));
    counts[idx]++;
  }});
  renderBarList(
    "ttcHist",
    counts.map((c, i) => [`${{(i / bins * ttcThr).toFixed(2)}}–${{((i + 1) / bins * ttcThr).toFixed(2)}}s`, c]),
    "#ef4444"
  );

  renderBarList(
    "hourBars",
    Object.entries(hoursMap).sort((a, b) => Number(a[0]) - Number(b[0])).map(([h, c]) => [`${{String(h).padStart(2, "0")}}:00`, c]),
    "#38bdf8"
  );

  // Events table
  document.getElementById("eventBody").innerHTML = scored.map(e => {{
    const flags = [
      e.hard_braking ? '<span class="badge b-high">brake</span>' : "",
      e.ped_evasive_reversal ? '<span class="badge b-high">reversal</span>' : "",
      e.turning ? '<span class="badge b-med">turn</span>' : "",
      e.outside_crossing ? '<span class="badge b-low">outside</span>' : "",
    ].filter(Boolean).join(" ");
    const cur = savedLabels[e.event_id] ?? e.label ?? "";
    return `<tr class="clickable" data-id="${{e.event_id}}" onclick="selectReplayEvent(${{e.event_id}}, false)">
      <td><strong>${{e.event_id}}</strong></td>
      <td>${{e.wall_time.split(" ")[1] || e.wall_time}}</td>
      <td>${{e.zone}}</td>
      <td>${{e.veh_class}}</td>
      <td>${{e.min_ttc.toFixed(2)}}s</td>
      <td>${{e.min_dist.toFixed(2)}}m</td>
      <td>${{e.d_cpa.toFixed(2)}}m</td>
      <td>${{e.max_drac.toFixed(1)}}</td>
      <td>${{e.pet_s != null ? e.pet_s.toFixed(2) + "s" : "—"}}</td>
      <td>${{e.veh_speed_kmh.toFixed(1)}}</td>
      <td>${{flags || "—"}}</td>
      <td onclick="event.stopPropagation()"><select class="lbl-sel" data-id="${{e.event_id}}">
        <option value="" ${{cur === "" ? "selected" : ""}}>—</option>
        <option value="true" ${{cur === "true" ? "selected" : ""}}>True near-miss</option>
        <option value="false" ${{cur === "false" ? "selected" : ""}}>False alarm</option>
      </select></td>
    </tr>`;
  }}).join("");

  document.querySelectorAll(".lbl-sel").forEach(sel => {{
    sel.onchange = () => {{
      savedLabels[sel.dataset.id] = sel.value;
      localStorage.setItem(LABEL_KEY, JSON.stringify(savedLabels));
      renderValidation();
    }};
  }});

  if ((selectedEventId == null || !scored.some(e => e.event_id === selectedEventId)) && scored.length) {{
    selectReplayEvent(scored[0].event_id, false);
  }} else {{
    highlightSelectedRow();
    drawReplayFrame();
  }}

  // Recommendations
  const recs = buildRecs(hotspots);
  document.getElementById("recList").innerHTML = recs.map(r => {{
    const bc = r.prio === "High" ? "b-high" : (r.prio === "Medium" ? "b-med" : "b-low");
    const replayBtn = r.worstId != null
      ? `<button class="btn" onclick="selectReplayEvent(${{r.worstId}}, true)">▶ Watch Worst Event Replay</button>`
      : "";
    return `<div class="rec ${{r.prio}}">
      <div class="top"><strong>[${{r.zone}}] ${{r.title}}</strong><span class="badge ${{bc}}">${{r.prio}} · n=${{r.n}}</span></div>
      <p>${{r.rationale}}</p>
      ${{replayBtn}}
    </div>`;
  }}).join("") || '<span class="muted">No recommendations.</span>';

  // Sensitivity
  const sensRows = [-0.25, 0, 0.25].map(d => {{
    const thr = Math.max(0.5, ttcThr + d);
    const sub = rawEvents.filter(e => activeVehs.has(e.veh_class) && e.min_ttc < thr && e.min_dist < distThr && e.d_cpa < cpaThr);
    const {{ hotspots: hs }} = scoreAndRank(sub, thr, distThr);
    return `<tr><td>${{thr.toFixed(2)}} s</td><td>${{sub.length}}</td><td><strong>${{hs[0] ? hs[0].zone : "—"}}</strong></td><td>${{hs.map(h => h.zone).join(" > ")}}</td></tr>`;
  }});
  document.getElementById("sensBody").innerHTML = sensRows.join("");

  renderValidation();
}}

document.getElementById("btnAutoHint").onclick = () => {{
  savedLabels = {{}};
  localStorage.removeItem(LABEL_KEY);
  render();
}};

document.getElementById("btnExportLabels").onclick = () => {{
  const cols = Object.keys(rawEvents[0] || {{}});
  const lines = [cols.join(",")];
  rawEvents.forEach(ev => {{
    const copy = {{ ...ev, label: savedLabels[ev.event_id] ?? ev.label ?? "" }};
    lines.push(cols.map(c => `"${{String(copy[c] ?? "").replace(/"/g, '""')}}"`).join(","));
  }});
  const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "safecross_events_labelled.csv";
  a.click();
}};

// Simple CSV parser for uploading custom results/events.csv directly into the browser app
document.getElementById("csvUpload").onchange = async e => {{
  const file = e.target.files[0];
  if (!file) return;
  const text = await file.text();
  const lines = text.trim().split(/\\r?\\n/);
  if (lines.length < 2) return;
  const headers = lines[0].split(",").map(h => h.replace(/^"|"$/g, "").trim());
  const parsed = lines.slice(1).map(ln => {{
    const vals = ln.match(/(".*?"|[^,]+)(?=\\s*,|\\s*$)/g) || [];
    const obj = {{}};
    headers.forEach((h, i) => obj[h] = (vals[i] || "").replace(/^"|"$/g, "").replace(/""/g, '"'));
    return obj;
  }});
  rawEvents = normalizeEvents(parsed);
  APP.summary = {{ video: file.name, is_synthetic: false, num_tracks: "—" }};
  selectedEventId = null;
  initRunMeta();
  rebuildVehChips();
  render();
}};

initRunMeta();
rebuildVehChips();
render();
startReplayLoop();
</script>
</body>
</html>"""
    out = rdir / "index.html"
    out.write_text(html_doc, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_interactive_dashboard()
    print(f"Built interactive dashboard at {p}")
