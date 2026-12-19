"""Event state machine, CSV schema export, and privacy-aware annotated clip writer.

Turns frame-level conflict flags into one consolidated near-miss event per
(pedestrian_id, vehicle_id) interaction using hysteresis, min duration, and cooldown.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from src.detect_track import VEHICLE_CLASSES
from src.ttc import TrackState, compute_pair_pet, is_conflict, pair_metrics
from src.zones import find_zone, is_outside_marked_crossing

logger = logging.getLogger(__name__)

EVENT_COLUMNS = [
    "event_id",
    "video",
    "t_start",
    "t_min",
    "t_end",
    "wall_time",
    "ped_id",
    "veh_id",
    "veh_class",
    "zone",
    "min_ttc",
    "min_dist",
    "d_cpa",
    "max_drac",
    "pet_s",
    "veh_speed_kmh",
    "ped_speed_ms",
    "veh_decel",
    "hard_braking",
    "ped_evasive_reversal",
    "evasive_action",
    "turning",
    "outside_crossing",
    "signal_state",
    "x_m",
    "y_m",
    "severity",
    "clip_path",
    "label",
    "reviewer",
    "is_synthetic",
]


@dataclass
class _ActiveInteraction:
    ped_id: int
    veh_id: int
    veh_class: str
    t_start: float
    t_last_conflict: float
    t_min: float
    frame_min: int
    min_ttc: float
    min_dist: float
    d_cpa_at_min: float
    max_drac: float
    veh_speed_kmh_at_min: float
    ped_speed_ms_at_min: float
    peak_decel: float
    ped_reversal_any: bool
    turning_any: bool
    outside_frames_s: float
    pos_m_at_min: np.ndarray
    ped_box_at_min: tuple[float, float, float, float] | None = None
    veh_box_at_min: tuple[float, float, float, float] | None = None
    frames_history: dict[int, tuple[tuple[float, float, float, float] | None, tuple[float, float, float, float] | None, float]] = field(default_factory=dict)


def _lookup_signal_state(timestamp_s: float, schedule: list[dict[str, Any]]) -> str:
    for slot in schedule:
        start = float(slot.get("start_s", -1.0))
        end = float(slot.get("end_s", -1.0))
        if start <= timestamp_s < end:
            return str(slot.get("state", "unknown"))
    return "unknown"


def _finalize_interaction(
    inter: _ActiveInteraction,
    event_id: int,
    video_name: str,
    start_dt: datetime,
    cfg: dict[str, Any],
    pet_s: float | None = None,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    zones = cfg.get("zones", {})
    nm_cfg = cfg.get("near_miss", {})
    zone = find_zone(inter.pos_m_at_min, zones)
    wall_time = start_dt + timedelta(seconds=inter.t_min)
    signal_state = _lookup_signal_state(inter.t_min, cfg.get("signal_schedule", []))
    hard_braking_thr = float(nm_cfg.get("hard_braking_ms2", 3.0))
    outside_thr = float(nm_cfg.get("outside_crossing_min_s", 0.5))

    hard_braking = bool(inter.peak_decel >= hard_braking_thr)
    ped_rev = bool(inter.ped_reversal_any)

    return {
        "event_id": event_id,
        "video": video_name,
        "t_start": round(inter.t_start, 3),
        "t_min": round(inter.t_min, 3),
        "t_end": round(inter.t_last_conflict, 3),
        "wall_time": wall_time.strftime("%Y-%m-%d %H:%M:%S"),
        "ped_id": inter.ped_id,
        "veh_id": inter.veh_id,
        "veh_class": inter.veh_class,
        "zone": zone,
        "min_ttc": round(inter.min_ttc, 3),
        "min_dist": round(inter.min_dist, 3),
        "d_cpa": round(inter.d_cpa_at_min, 3),
        "max_drac": round(inter.max_drac, 2),
        "pet_s": round(pet_s, 3) if (pet_s is not None and np.isfinite(pet_s)) else "",
        "veh_speed_kmh": round(inter.veh_speed_kmh_at_min, 2),
        "ped_speed_ms": round(inter.ped_speed_ms_at_min, 2),
        "veh_decel": round(inter.peak_decel, 2),
        "hard_braking": hard_braking,
        "ped_evasive_reversal": ped_rev,
        "evasive_action": bool(hard_braking or ped_rev),
        "turning": bool(inter.turning_any),
        "outside_crossing": bool(inter.outside_frames_s >= outside_thr),
        "signal_state": signal_state,
        "x_m": round(float(inter.pos_m_at_min[0]), 3),
        "y_m": round(float(inter.pos_m_at_min[1]), 3),
        "severity": 0.0,  # populated by scoring.py
        "clip_path": "",
        "label": "",
        "reviewer": "",
        "is_synthetic": bool(is_synthetic),
    }


def detect_near_miss_events(
    track_states: dict[int, list[TrackState]],
    cfg: dict[str, Any],
    video_name: str,
    is_synthetic: bool = False,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Run the pairwise TTC/CPA state machine over world-space track states.

    Returns ``(events, exposure_counts)`` where ``exposure_counts`` maps each
    zone name to the number of unique pedestrian tracks observed in that zone.
    """
    nm_cfg = cfg.get("near_miss", {})
    zones = cfg.get("zones", {})
    marked_crossings = list(cfg.get("marked_crossings", []))
    road_poly = cfg.get("road_polygon") or cfg.get("calibration", {}).get("roi_m")
    ped_radius = float(nm_cfg.get("ped_radius_m", 0.4))
    veh_radii = dict(nm_cfg.get("vehicle_radii_m", {}))
    min_closing = float(nm_cfg.get("min_closing_speed", 0.1))
    min_duration_s = float(nm_cfg.get("min_duration_s", 0.3))
    close_gap_s = float(nm_cfg.get("close_gap_s", 1.0))
    cooldown_s = float(nm_cfg.get("cooldown_s", 3.0))

    start_str = str(cfg.get("video", {}).get("start_time", "2026-01-15 17:30:00"))
    try:
        start_dt = datetime.strptime(start_str, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        start_dt = datetime(2026, 1, 15, 17, 30, 0)

    # Index states by frame and compute exposure (unique pedestrians per zone)
    peds_by_frame: dict[int, list[TrackState]] = defaultdict(list)
    vehs_by_frame: dict[int, list[TrackState]] = defaultdict(list)
    frame_times: dict[int, float] = {}
    zone_ped_ids: dict[str, set[int]] = {z: set() for z in zones}

    for states in track_states.values():
        for s in states:
            frame_times[s.frame_idx] = s.timestamp_s
            if s.cls_name == "person":
                peds_by_frame[s.frame_idx].append(s)
                z = find_zone(s.pos_m, zones)
                if z in zone_ped_ids:
                    zone_ped_ids[z].add(s.track_id)
            elif s.cls_name in VEHICLE_CLASSES:
                vehs_by_frame[s.frame_idx].append(s)

    sorted_frames = sorted(frame_times.keys())
    if len(sorted_frames) >= 2:
        dt_step = float(np.median(np.diff([frame_times[f] for f in sorted_frames])))
    else:
        dt_step = 0.04

    active: dict[tuple[int, int], _ActiveInteraction] = {}
    last_event_end: dict[tuple[int, int], float] = {}
    events: list[dict[str, Any]] = []
    next_id = 1

    def _try_close(pair_key: tuple[int, int]) -> None:
        nonlocal next_id
        inter = active.pop(pair_key)
        duration = inter.t_last_conflict - inter.t_start
        if duration >= min_duration_s:
            pet_val = compute_pair_pet(
                track_states.get(inter.ped_id, []),
                track_states.get(inter.veh_id, []),
                conflict_radius_m=float(nm_cfg.get("cpa_threshold", 1.5)) + 0.5,
            )
            ev = _finalize_interaction(
                inter,
                next_id,
                video_name,
                start_dt,
                cfg,
                pet_s=pet_val,
                is_synthetic=is_synthetic,
            )
            ev["_frame_min"] = inter.frame_min
            ev["_frames_history"] = inter.frames_history
            events.append(ev)
            last_event_end[pair_key] = inter.t_last_conflict
            next_id += 1

    for f_idx in sorted_frames:
        t_cur = frame_times[f_idx]
        peds = peds_by_frame.get(f_idx, [])
        vehs = vehs_by_frame.get(f_idx, [])

        for p in peds:
            outside = is_outside_marked_crossing(p.pos_m, zones, marked_crossings, road_poly)
            for v in vehs:
                pair_key = (p.track_id, v.track_id)
                if pair_key in last_event_end and (t_cur - last_event_end[pair_key]) < cooldown_s:
                    continue

                v_radius = float(veh_radii.get(v.cls_name, 1.0))
                m = pair_metrics(
                    p.pos_m,
                    p.vel_ms,
                    v.pos_m,
                    v.vel_ms,
                    veh_radius=v_radius,
                    ped_radius=ped_radius,
                    min_closing_speed=min_closing,
                )
                flagged = is_conflict(m, v.speed_ms, nm_cfg)

                if flagged:
                    if pair_key not in active:
                        active[pair_key] = _ActiveInteraction(
                            ped_id=p.track_id,
                            veh_id=v.track_id,
                            veh_class=v.cls_name,
                            t_start=t_cur,
                            t_last_conflict=t_cur,
                            t_min=t_cur,
                            frame_min=f_idx,
                            min_ttc=m["ttc"],
                            min_dist=m["dist"],
                            d_cpa_at_min=m["d_cpa"],
                            max_drac=m["drac"],
                            veh_speed_kmh_at_min=v.speed_ms * 3.6,
                            ped_speed_ms_at_min=p.speed_ms,
                            peak_decel=v.decel_ms2,
                            ped_reversal_any=p.heading_reversal,
                            turning_any=v.turning,
                            outside_frames_s=dt_step if outside else 0.0,
                            pos_m_at_min=p.pos_m.copy(),
                            ped_box_at_min=p.box_xyxy,
                            veh_box_at_min=v.box_xyxy,
                        )
                    else:
                        inter = active[pair_key]
                        inter.t_last_conflict = t_cur
                        inter.max_drac = max(inter.max_drac, m["drac"])
                        inter.peak_decel = max(inter.peak_decel, v.decel_ms2)
                        inter.ped_reversal_any = inter.ped_reversal_any or p.heading_reversal
                        inter.turning_any = inter.turning_any or v.turning
                        if outside:
                            inter.outside_frames_s += dt_step
                        if m["ttc"] < inter.min_ttc:
                            inter.min_ttc = m["ttc"]
                            inter.min_dist = m["dist"]
                            inter.d_cpa_at_min = m["d_cpa"]
                            inter.t_min = t_cur
                            inter.frame_min = f_idx
                            inter.veh_speed_kmh_at_min = v.speed_ms * 3.6
                            inter.ped_speed_ms_at_min = p.speed_ms
                            inter.pos_m_at_min = p.pos_m.copy()
                            inter.ped_box_at_min = p.box_xyxy
                            inter.veh_box_at_min = v.box_xyxy
                    active[pair_key].frames_history[f_idx] = (p.box_xyxy, v.box_xyxy, m["ttc"])

        # Close interactions whose hysteresis gap elapsed
        to_close = [k for k, inter in active.items() if (t_cur - inter.t_last_conflict) >= close_gap_s]
        for k in to_close:
            _try_close(k)

    # Flush remaining active interactions at end of video
    for k in list(active.keys()):
        _try_close(k)

    exposure_counts: dict[int, dict[str, Any]] = {}
    for idx, (z, pid_set) in enumerate(zone_ped_ids.items()):
        exposure_counts[idx] = {
            "zone": z,
            "video": video_name,
            "pedestrian_crossings": len(pid_set),
            "is_synthetic": bool(is_synthetic),
        }

    logger.info("Detected %d near-miss events in %s.", len(events), video_name)
    return events, exposure_counts


def extract_event_replays(
    events: list[dict[str, Any]],
    track_states: dict[int, list[TrackState]],
    cfg: dict[str, Any],
    pre_s: float = 2.0,
    post_s: float = 2.0,
) -> dict[str, list[dict[str, float | None]]]:
    """Extract synchronized world-space trajectory samples for browser Canvas replay.

    Works identically for both real YOLOv8 tracks and synthetic demo tracks so
    users can replay, scrub, and inspect every flagged near-miss visually.
    """
    nm_cfg = cfg.get("near_miss", {})
    ped_r = float(nm_cfg.get("ped_radius_m", 0.4))
    veh_radii = dict(nm_cfg.get("vehicle_radii_m", {}))
    min_closing = float(nm_cfg.get("min_closing_speed", 0.1))

    replays: dict[str, list[dict[str, float | None]]] = {}
    for ev in events:
        eid = str(ev["event_id"])
        t_lo = float(ev["t_start"]) - pre_s
        t_hi = float(ev["t_end"]) + post_s
        p_map = {
            s.frame_idx: s
            for s in track_states.get(int(ev["ped_id"]), [])
            if t_lo <= s.timestamp_s <= t_hi
        }
        v_map = {
            s.frame_idx: s
            for s in track_states.get(int(ev["veh_id"]), [])
            if t_lo <= s.timestamp_s <= t_hi
        }
        common = sorted(set(p_map.keys()) & set(v_map.keys()))
        if not common:
            continue
        step = max(1, len(common) // 70)
        vr = float(veh_radii.get(ev.get("veh_class", "car"), 1.0))
        frames_out: list[dict[str, float | None]] = []
        for f_idx in common[::step]:
            ps = p_map[f_idx]
            vs = v_map[f_idx]
            m = pair_metrics(
                ps.pos_m,
                ps.vel_ms,
                vs.pos_m,
                vs.vel_ms,
                veh_radius=vr,
                ped_radius=ped_r,
                min_closing_speed=min_closing,
            )
            frames_out.append(
                {
                    "t": round(ps.timestamp_s, 3),
                    "px": round(float(ps.pos_m[0]), 3),
                    "py": round(float(ps.pos_m[1]), 3),
                    "pvx": round(float(ps.vel_ms[0]), 3),
                    "pvy": round(float(ps.vel_ms[1]), 3),
                    "vx": round(float(vs.pos_m[0]), 3),
                    "vy": round(float(vs.pos_m[1]), 3),
                    "vvx": round(float(vs.vel_ms[0]), 3),
                    "vvy": round(float(vs.vel_ms[1]), 3),
                    "vspd": round(vs.speed_ms * 3.6, 1),
                    "pspd": round(ps.speed_ms, 2),
                    "dist": round(m["dist"], 2),
                    "ttc": round(m["ttc"], 2) if np.isfinite(m["ttc"]) else None,
                    "drac": round(m["drac"], 1),
                    "cpa": round(m["d_cpa"], 2),
                }
            )
        replays[eid] = frames_out
    return replays


def reencode_h264(raw_path: str | Path, out_path: str | Path) -> Path:
    """Re-encode OpenCV mp4v output to browser-playable H.264 if ffmpeg is installed."""
    raw_path = Path(raw_path)
    out_path = Path(out_path)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        logger.warning("ffmpeg not found on PATH; keeping OpenCV-encoded clip at %s.", raw_path)
        if raw_path != out_path:
            shutil.move(str(raw_path), str(out_path))
        return out_path

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_path),
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "23",
        "-loglevel",
        "error",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and out_path.exists():
        raw_path.unlink(missing_ok=True)
        return out_path
    logger.warning("ffmpeg re-encode failed (%s); keeping raw clip.", res.stderr.strip())
    if raw_path != out_path:
        shutil.move(str(raw_path), str(out_path))
    return out_path


def _blur_region(frame: np.ndarray, box: tuple[int, int, int, int], ksize: int = 25) -> None:
    import cv2  # type: ignore

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    k = max(3, int(ksize))
    if k % 2 == 0:
        k += 1
    roi = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def annotate_clip_frame(
    frame: np.ndarray,
    ped_box: tuple[float, float, float, float] | None,
    veh_box: tuple[float, float, float, float] | None,
    event: dict[str, Any],
    ttc_val: float | None = None,
    blur_privacy: bool = True,
    blur_kernel: int = 25,
) -> np.ndarray:
    """Draw conflict boxes, connecting line, TTC readout, and privacy blur on a frame."""
    import cv2  # type: ignore

    out = frame.copy()
    p_foot = None
    v_foot = None

    if ped_box is not None:
        px1, py1, px2, py2 = [int(round(v)) for v in ped_box]
        if blur_privacy:
            head_y2 = py1 + max(4, int((py2 - py1) * 0.30))
            _blur_region(out, (px1, py1, px2, head_y2), ksize=blur_kernel)
        cv2.rectangle(out, (px1, py1), (px2, py2), (0, 215, 255), 2)
        cv2.putText(
            out,
            f"Ped #{event['ped_id']}",
            (px1, max(16, py1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 215, 255),
            2,
        )
        p_foot = ((px1 + px2) // 2, py2)

    if veh_box is not None:
        vx1, vy1, vx2, vy2 = [int(round(v)) for v in veh_box]
        if blur_privacy:
            plate_y1 = vy1 + int((vy2 - vy1) * 0.65)
            _blur_region(out, (vx1, plate_y1, vx2, vy2), ksize=blur_kernel)
        cv2.rectangle(out, (vx1, vy1), (vx2, vy2), (0, 60, 255), 2)
        cv2.putText(
            out,
            f"{event['veh_class']} #{event['veh_id']}",
            (vx1, max(16, vy1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 60, 255),
            2,
        )
        v_foot = ((vx1 + vx2) // 2, vy2)

    if p_foot is not None and v_foot is not None:
        cv2.line(out, p_foot, v_foot, (0, 0, 255), 2, cv2.LINE_AA)

    ttc_display = f"{ttc_val:.2f}s" if (ttc_val is not None and np.isfinite(ttc_val)) else f"{event['min_ttc']:.2f}s"
    hud = (
        f"Event #{event['event_id']} | Zone: {event['zone']} | "
        f"TTC: {ttc_display} | Dist: {event['min_dist']:.1f}m | "
        f"Speed: {event['veh_speed_kmh']:.1f} km/h"
    )
    cv2.rectangle(out, (8, 8), (min(out.shape[1] - 8, 760), 38), (20, 20, 20), -1)
    cv2.putText(out, hud, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def export_event_clips(
    video_path: str | Path,
    events: list[dict[str, Any]],
    clips_dir: str | Path,
    cfg: dict[str, Any],
    fps: float,
) -> None:
    """Export annotated before/after clips for every event using a rolling frame buffer."""
    if not events:
        return
    import cv2  # type: ignore

    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    nm_cfg = cfg.get("near_miss", {})
    priv_cfg = cfg.get("privacy", {})
    pre_s = float(nm_cfg.get("clip_pre_s", 3.0))
    post_s = float(nm_cfg.get("clip_post_s", 3.0))
    blur_privacy = bool(priv_cfg.get("blur_clips", True))
    blur_kernel = int(priv_cfg.get("blur_kernel", 25))
    do_reencode = bool(priv_cfg.get("export_reencode_h264", True))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Could not reopen %s to export clips.", video_path)
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pre_frames = max(1, int(round(pre_s * fps)))
    post_frames = max(1, int(round(post_s * fps)))

    # Map start_frame -> list of event dicts
    pending: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        f_start = max(0, int(round(ev["t_start"] * fps)))
        pending[f_start].append(ev)

    buffer: deque[tuple[int, np.ndarray]] = deque(maxlen=pre_frames)
    writers: list[tuple[dict[str, Any], Any, Path, Path, int]] = []  # (ev, writer, raw, final, end_frame)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    frame_idx = 0
    max_needed = max(int(round(ev["t_end"] * fps)) + post_frames for ev in events)

    while frame_idx <= max_needed:
        ok, frame = cap.read()
        if not ok:
            break

        # Open writers for events starting now, flushing rolling pre-buffer
        if frame_idx in pending:
            for ev in pending[frame_idx]:
                raw_path = clips_dir / f"event_{ev['event_id']:04d}_raw.mp4"
                final_path = clips_dir / f"event_{ev['event_id']:04d}.mp4"
                writer = cv2.VideoWriter(str(raw_path), fourcc, fps, (w, h))
                hist = ev.get("_frames_history", {})
                for buf_idx, buf_frame in buffer:
                    pb, vb, ttc_v = hist.get(buf_idx, (None, None, None))
                    writer.write(annotate_clip_frame(buf_frame, pb, vb, ev, ttc_v, blur_privacy, blur_kernel))
                end_f = int(round(ev["t_end"] * fps)) + post_frames
                writers.append((ev, writer, raw_path, final_path, end_f))

        still_open = []
        for ev, writer, raw_path, final_path, end_f in writers:
            hist = ev.get("_frames_history", {})
            pb, vb, ttc_v = hist.get(frame_idx, (None, None, None))
            writer.write(annotate_clip_frame(frame, pb, vb, ev, ttc_v, blur_privacy, blur_kernel))
            if frame_idx >= end_f:
                writer.release()
                if do_reencode:
                    out_p = reencode_h264(raw_path, final_path)
                else:
                    raw_path.replace(final_path)
                    out_p = final_path
                ev["clip_path"] = out_p.as_posix()
            else:
                still_open.append((ev, writer, raw_path, final_path, end_f))
        writers = still_open

        buffer.append((frame_idx, frame.copy()))
        frame_idx += 1

    cap.release()
    for ev, writer, raw_path, final_path, _ in writers:
        writer.release()
        if do_reencode:
            out_p = reencode_h264(raw_path, final_path)
        else:
            raw_path.replace(final_path)
            out_p = final_path
        ev["clip_path"] = out_p.as_posix()

    # Drop private temporary keys before CSV serialization
    for ev in events:
        ev.pop("_frame_min", None)
        ev.pop("_frames_history", None)
