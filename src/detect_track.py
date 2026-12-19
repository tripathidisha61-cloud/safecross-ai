"""YOLOv8 detection + multi-object tracking (ByteTrack / BoT-SORT).

Includes:
- Bottom-center ground-contact extraction (feet / wheel bottoms).
- Rider-overlap exclusion (avoids counting motorcyclists/cyclists as pedestrians).
- Track length / tiny-box filtering and small-gap linear interpolation.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

COCO_CLASS_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}
TWO_WHEELER_CLASSES = {"bicycle", "motorcycle"}


@dataclass
class Detection:
    """Single tracked object detection in one frame."""

    frame_idx: int
    timestamp_s: float
    track_id: int
    cls_name: str
    box_xyxy: tuple[float, float, float, float]
    foot_px: tuple[float, float]
    conf: float = 1.0
    is_rider: bool = False


def box_overlap_ratio(
    inner_xyxy: tuple[float, float, float, float],
    outer_xyxy: tuple[float, float, float, float],
) -> float:
    """Fraction of ``inner_xyxy`` area that lies inside ``outer_xyxy``."""
    ix1 = max(inner_xyxy[0], outer_xyxy[0])
    iy1 = max(inner_xyxy[1], outer_xyxy[1])
    ix2 = min(inner_xyxy[2], outer_xyxy[2])
    iy2 = min(inner_xyxy[3], outer_xyxy[3])
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    inner_area = max(0.0, inner_xyxy[2] - inner_xyxy[0]) * max(0.0, inner_xyxy[3] - inner_xyxy[1])
    if inner_area <= 1e-6:
        return 0.0
    return inter_area / inner_area


def mark_two_wheeler_riders(
    frame_detections: list[Detection],
    overlap_threshold: float = 0.5,
) -> list[Detection]:
    """Flag person boxes heavily overlapping a motorcycle or bicycle as riders.

    COCO has no separate ``rider`` class; on Indian roads this prevents a rider
    from generating false pedestrian-vehicle conflicts with their own bike.
    """
    two_wheelers = [d for d in frame_detections if d.cls_name in TWO_WHEELER_CLASSES]
    if not two_wheelers:
        return frame_detections

    for det in frame_detections:
        if det.cls_name != "person":
            continue
        for tw in two_wheelers:
            # Expand the two-wheeler box slightly upward since a rider's head extends above the bike box
            tx1, ty1, tx2, ty2 = tw.box_xyxy
            tw_h = max(1.0, ty2 - ty1)
            expanded_tw = (tx1, ty1 - 0.35 * tw_h, tx2, ty2)
            if box_overlap_ratio(det.box_xyxy, expanded_tw) >= overlap_threshold:
                det.is_rider = True
                break
    return frame_detections


def filter_and_interpolate_tracks(
    detections: list[Detection],
    fps: float,
    min_track_frames: int = 10,
    min_box_height_px: float = 18.0,
    max_gap_frames: int = 3,
    rider_overlap_threshold: float = 0.5,
) -> dict[int, list[Detection]]:
    """Filter noisy tracks, exclude riders, and linearly interpolate short gaps."""
    if fps <= 0:
        raise ValueError(f"FPS must be positive, got {fps}")

    # Step 1: Rider tagging per frame
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    for d in detections:
        box_h = d.box_xyxy[3] - d.box_xyxy[1]
        if box_h >= min_box_height_px:
            by_frame[d.frame_idx].append(d)

    for f_dets in by_frame.values():
        mark_two_wheeler_riders(f_dets, overlap_threshold=rider_overlap_threshold)

    # Step 2: Group by track_id
    tracks: dict[int, list[Detection]] = defaultdict(list)
    for f_dets in by_frame.values():
        for d in f_dets:
            if d.is_rider:
                continue
            tracks[d.track_id].append(d)

    # Step 3: Filter short tracks & interpolate small missing-frame gaps
    cleaned: dict[int, list[Detection]] = {}
    for tid, dets in tracks.items():
        dets.sort(key=lambda item: item.frame_idx)
        # Keep majority class for stability
        cls_counts: dict[str, int] = defaultdict(int)
        for d in dets:
            cls_counts[d.cls_name] += 1
        dominant_cls = max(cls_counts.items(), key=lambda kv: kv[1])[0]

        if len(dets) < min_track_frames:
            continue

        filled: list[Detection] = []
        for idx, curr in enumerate(dets):
            curr.cls_name = dominant_cls
            filled.append(curr)
            if idx + 1 >= len(dets):
                continue
            nxt = dets[idx + 1]
            gap = nxt.frame_idx - curr.frame_idx - 1
            if 1 <= gap <= max_gap_frames:
                for step in range(1, gap + 1):
                    alpha = step / (gap + 1)
                    f_idx = curr.frame_idx + step
                    box = tuple(
                        curr.box_xyxy[k] + alpha * (nxt.box_xyxy[k] - curr.box_xyxy[k])
                        for k in range(4)
                    )
                    foot = ((box[0] + box[2]) / 2.0, box[3])
                    filled.append(
                        Detection(
                            frame_idx=f_idx,
                            timestamp_s=f_idx / fps,
                            track_id=tid,
                            cls_name=dominant_cls,
                            box_xyxy=box,  # type: ignore[arg-type]
                            foot_px=foot,
                            conf=min(curr.conf, nxt.conf),
                            is_rider=False,
                        )
                    )
        cleaned[tid] = filled

    logger.info(
        "Track filtering kept %d/%d tracks (min_frames=%d, min_box_h=%.1fpx, max_gap=%d).",
        len(cleaned),
        len(tracks),
        min_track_frames,
        min_box_height_px,
        max_gap_frames,
    )
    return cleaned


def run_detection_tracking(
    video_path: str | Path,
    cfg: dict[str, Any],
) -> tuple[list[Detection], dict[str, Any]]:
    """Run Ultralytics YOLOv8 + ByteTrack/BoT-SORT over a video file.

    Returns raw detections list and video metadata dictionary.
    """
    import cv2  # type: ignore
    from ultralytics import YOLO  # type: ignore

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    meta_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = float(cfg.get("video", {}).get("fps_override") or meta_fps or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    model_cfg = cfg.get("model", {})
    vid_stride = max(1, int(cfg.get("video", {}).get("vid_stride", 1)))
    weights = model_cfg.get("weights", "yolov8m.pt")
    tracker = model_cfg.get("tracker", "bytetrack.yaml")
    classes = list(model_cfg.get("classes", [0, 1, 2, 3, 5, 7]))
    imgsz = int(model_cfg.get("imgsz", 960))
    conf = float(model_cfg.get("conf", 0.35))
    iou = float(model_cfg.get("iou", 0.50))
    half = bool(model_cfg.get("half", False))

    logger.info(
        "Running YOLOv8 tracking: weights=%s tracker=%s imgsz=%d stride=%d fps=%.2f",
        weights,
        tracker,
        imgsz,
        vid_stride,
        fps,
    )

    model = YOLO(weights)
    results = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker=tracker,
        classes=classes,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        half=half,
        vid_stride=vid_stride,
        verbose=False,
    )

    detections: list[Detection] = []
    processed = 0
    for step_idx, r in enumerate(results):
        frame_idx = step_idx * vid_stride
        processed += 1
        if r.boxes is None or r.boxes.id is None:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.int().cpu().tolist()
        clss = r.boxes.cls.int().cpu().tolist()
        confs = r.boxes.conf.cpu().tolist()
        t_s = frame_idx / fps
        for (x1, y1, x2, y2), tid, cid, cf in zip(xyxy, ids, clss, confs):
            cls_name = COCO_CLASS_NAMES.get(cid)
            if cls_name is None:
                continue
            foot = ((float(x1) + float(x2)) / 2.0, float(y2))
            detections.append(
                Detection(
                    frame_idx=frame_idx,
                    timestamp_s=t_s,
                    track_id=int(tid),
                    cls_name=cls_name,
                    box_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    foot_px=foot,
                    conf=float(cf),
                )
            )

    meta = {
        "video_path": str(video_path),
        "video_name": video_path.name,
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "processed_frames": processed,
        "vid_stride": vid_stride,
        "weights": weights,
        "tracker": tracker,
    }
    logger.info("Finished tracking %d frames -> %d raw detections.", processed, len(detections))
    return detections, meta
