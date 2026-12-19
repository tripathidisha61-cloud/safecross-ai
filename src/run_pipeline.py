"""End-to-end SafeCross AI pipeline runner.

Usage (real CCTV video):
    python -m src.run_pipeline --video data/videos/junction1.mp4 --config config/config.yaml

Usage (synthetic smoke-test demo, clearly flagged as synthetic):
    python -m src.run_pipeline --demo-synthetic --config config/config.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

from src.build_web_app import build_interactive_dashboard
from src.calibrate import load_calibration, point_in_polygon, to_world
from src.demo_data import attach_synthetic_demo_metadata, generate_synthetic_tracks
from src.detect_track import filter_and_interpolate_tracks, run_detection_tracking
from src.events import EVENT_COLUMNS, detect_near_miss_events, export_event_clips, extract_event_replays
from src.recommend import recommend_all_zones
from src.report import write_report_artifacts
from src.scoring import rank_zones, score_events, sensitivity_check
from src.ttc import TrackState, build_track_states

logger = logging.getLogger(__name__)


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if rows:
            fieldnames = list(rows[0].keys())
        else:
            fieldnames = []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_pipeline(
    cfg: dict[str, Any],
    video_path: str | Path | None = None,
    results_dir: str | Path = "results",
    demo_synthetic: bool = False,
    export_clips: bool = True,
) -> dict[str, Any]:
    """Execute the full SafeCross AI pipeline and persist CSV/JSON outputs."""
    t_wall_start = time.perf_counter()
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = results_dir / "clips"

    tr_cfg = cfg.get("tracking", {})
    nm_cfg = cfg.get("near_miss", {})
    calib_cfg = cfg.get("calibration", {})
    roi_m = calib_cfg.get("roi_m")

    if demo_synthetic:
        logger.info("Running in --demo-synthetic mode (outputs flagged is_synthetic=True).")
        video_name = "synthetic_demo_junction.mp4"
        fps = 20.0
        track_states = generate_synthetic_tracks(seed=seed, fps=fps)
        meta: dict[str, Any] = {
            "video_name": video_name,
            "mode": "synthetic_demo",
            "fps": fps,
            "processed_frames": max((s.frame_idx for st in track_states.values() for s in st), default=0),
            "weights": "none (synthetic)",
            "tracker": "none (synthetic)",
        }
        raw_events, exposure_map = detect_near_miss_events(
            track_states, cfg, video_name=video_name, is_synthetic=True
        )
        attach_synthetic_demo_metadata(raw_events)
        for ev in raw_events:
            ev.pop("_frame_min", None)
            ev.pop("_frames_history", None)
    else:
        if video_path is None:
            raise ValueError("Provide --video <path> or use --demo-synthetic.")
        calib_file = calib_cfg.get("file", "config/calib_junction1.json")
        h_mat, _ = load_calibration(calib_file)
        detections, meta = run_detection_tracking(video_path, cfg)
        fps = float(meta["fps"])
        cleaned_tracks = filter_and_interpolate_tracks(
            detections,
            fps=fps,
            min_track_frames=int(tr_cfg.get("min_track_frames", 10)),
            min_box_height_px=float(tr_cfg.get("min_box_height_px", 18.0)),
            max_gap_frames=int(tr_cfg.get("max_gap_frames", 3)),
            rider_overlap_threshold=float(tr_cfg.get("rider_overlap_threshold", 0.5)),
        )

        track_states: dict[int, list[TrackState]] = {}
        for tid, dets in cleaned_tracks.items():
            world_pts = []
            keep_dets = []
            for d in dets:
                wpt = to_world(d.foot_px, h_mat)
                if roi_m and not point_in_polygon(wpt, roi_m):
                    continue
                world_pts.append(wpt)
                keep_dets.append(d)
            if len(keep_dets) < 2:
                continue
            track_states[tid] = build_track_states(
                frame_indices=[d.frame_idx for d in keep_dets],
                timestamps_s=[d.timestamp_s for d in keep_dets],
                track_id=tid,
                cls_name=keep_dets[0].cls_name,
                world_points_m=world_pts,
                velocity_window_s=float(tr_cfg.get("velocity_window_s", 0.5)),
                smoothing_method=str(tr_cfg.get("smoothing_method", "regression")),
                stationary_speed_ms=float(tr_cfg.get("stationary_speed_ms", 0.3)),
                turning_heading_deg=float(nm_cfg.get("turning_heading_deg", 25.0)),
                reversal_heading_deg=float(nm_cfg.get("ped_reversal_deg", 100.0)),
                reversal_min_speed_ms=float(nm_cfg.get("ped_reversal_min_speed_ms", 0.5)),
                boxes_xyxy=[d.box_xyxy for d in keep_dets],
                feet_px=[d.foot_px for d in keep_dets],
            )

        raw_events, exposure_map = detect_near_miss_events(
            track_states, cfg, video_name=meta["video_name"], is_synthetic=False
        )
        if export_clips and raw_events:
            export_event_clips(video_path, raw_events, clips_dir, cfg, fps=fps)
        else:
            for ev in raw_events:
                ev.pop("_frame_min", None)
                ev.pop("_frames_history", None)

    score_events(raw_events, cfg)
    replays = extract_event_replays(raw_events, track_states, cfg)
    (results_dir / "replays.json").write_text(json.dumps(replays), encoding="utf-8")
    exposure_rows = list(exposure_map.values())
    ranked_zones = rank_zones(raw_events, exposure_rows=exposure_rows, cfg=cfg)
    recommendations = recommend_all_zones(raw_events, cfg)
    sensitivity = sensitivity_check(raw_events, cfg)

    elapsed_s = time.perf_counter() - t_wall_start
    proc_fps = (meta["processed_frames"] / elapsed_s) if elapsed_s > 0 else 0.0

    extra_cols = [c for c in ("vehicle_weight", "is_night", "time_factor", "weighted_score") if raw_events]
    _write_csv(results_dir / "events.csv", raw_events, fieldnames=EVENT_COLUMNS + extra_cols)
    _write_csv(
        results_dir / "exposure.csv",
        exposure_rows,
        fieldnames=["zone", "video", "pedestrian_crossings", "is_synthetic"],
    )
    _write_csv(results_dir / "hotspots.csv", ranked_zones)
    _write_csv(results_dir / "recommendations.csv", recommendations)

    summary = {
        "video": meta["video_name"],
        "mode": meta.get("mode", "real_video"),
        "is_synthetic": bool(demo_synthetic),
        "weights": meta.get("weights"),
        "tracker": meta.get("tracker"),
        "fps": meta["fps"],
        "processed_frames": meta["processed_frames"],
        "runtime_s": round(elapsed_s, 3),
        "processing_fps": round(proc_fps, 2),
        "num_tracks": len(track_states),
        "num_events": len(raw_events),
        "worst_zone": ranked_zones[0]["zone"] if ranked_zones else None,
        "sensitivity": sensitivity,
    }
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    svg_path, html_path = write_report_artifacts(
        results_dir, raw_events, ranked_zones, recommendations, cfg, summary=summary
    )
    dash_path = build_interactive_dashboard(results_dir=results_dir, config_path="config/config.yaml")
    summary["svg_map"] = svg_path.as_posix()
    summary["authority_report"] = html_path.as_posix()
    summary["interactive_dashboard"] = dash_path.as_posix()
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info(
        "Done in %.2fs | tracks=%d | events=%d | worst_zone=%s",
        elapsed_s,
        len(track_states),
        len(raw_events),
        summary["worst_zone"],
    )
    return summary


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SafeCross AI end-to-end near-miss analysis pipeline.")
    parser.add_argument("--video", default=None, help="Path to input junction video.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to YAML config file.")
    parser.add_argument("--results-dir", default="results", help="Output directory.")
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Run pipeline on synthetic demo trajectories (flagged is_synthetic=True).",
    )
    parser.add_argument("--no-clips", action="store_true", help="Skip exporting annotated event video clips.")
    return parser.parse_args(list(argv) if argv is not None else None)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()
    cfg = load_config(args.config)
    summary = run_pipeline(
        cfg=cfg,
        video_path=args.video,
        results_dir=args.results_dir,
        demo_synthetic=args.demo_synthetic,
        export_clips=not args.no_clips,
    )
    print(json.dumps(summary, indent=2))
