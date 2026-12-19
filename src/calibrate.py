"""Ground-plane homography calibration (image pixels -> world meters).

Maps ground contact points (foot/wheel bottoms) from camera pixel coordinates
to top-down metric coordinates using a 3x3 homography matrix:

    [x', y', w']^T = H @ [u, v, 1]^T   ->   (X, Y) = (x'/w', y'/w')

Assumes a locally flat road plane. Accuracy degrades away from the clicked
calibration points, so restrict analysis to a configured ROI.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def _compute_homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Normalized Direct Linear Transform (DLT) fallback when OpenCV is absent."""
    n = src.shape[0]
    if n < 4:
        raise ValueError("At least 4 point correspondences are required.")

    def _norm(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = pts.mean(axis=0)
        std = pts.std(axis=0)
        scale = np.sqrt(2.0) / max(float(np.mean(std)), 1e-9)
        t = np.array(
            [[scale, 0.0, -scale * mean[0]], [0.0, scale, -scale * mean[1]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])
        normed = (t @ pts_h.T).T
        return normed[:, :2], t

    src_n, t_src = _norm(src.astype(np.float64))
    dst_n, t_dst = _norm(dst.astype(np.float64))

    rows = []
    for (u, v), (x, y) in zip(src_n, dst_n):
        rows.append([-u, -v, -1.0, 0.0, 0.0, 0.0, u * x, v * x, x])
        rows.append([0.0, 0.0, 0.0, -u, -v, -1.0, u * y, v * y, y])
    a = np.asarray(rows, dtype=np.float64)
    _, _, vt = np.linalg.svd(a)
    h_norm = vt[-1].reshape(3, 3)
    h = np.linalg.inv(t_dst) @ h_norm @ t_src
    if abs(h[2, 2]) > 1e-12:
        h = h / h[2, 2]
    return h


def compute_homography(
    src_points_px: Sequence[Sequence[float]],
    dst_points_m: Sequence[Sequence[float]],
    use_ransac: bool = True,
    ransac_thresh: float = 3.0,
) -> np.ndarray:
    """Compute a 3x3 homography mapping pixel points to world meters."""
    src = np.asarray(src_points_px, dtype=np.float64)
    dst = np.asarray(dst_points_m, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 4:
        raise ValueError("src_points_px and dst_points_m must both have shape (N, 2) with N >= 4.")

    try:
        import cv2  # type: ignore

        method = cv2.RANSAC if (use_ransac and len(src) > 4) else 0
        h, _ = cv2.findHomography(
            src.astype(np.float32),
            dst.astype(np.float32),
            method=method,
            ransacReprojThreshold=ransac_thresh,
        )
        if h is None:
            raise RuntimeError("cv2.findHomography failed to find a valid matrix.")
        h = h.astype(np.float64)
        if abs(h[2, 2]) > 1e-12:
            h /= h[2, 2]
        return h
    except ImportError:
        logger.warning("OpenCV not installed; using normalized DLT homography solver.")
        return _compute_homography_dlt(src, dst)


def apply_homography(points: Sequence[Sequence[float]] | np.ndarray, h: np.ndarray) -> np.ndarray:
    """Transform an array of 2D points (N, 2) using a 3x3 homography matrix."""
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 2)
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)

    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    proj = (np.asarray(h, dtype=np.float64) @ pts_h.T).T
    w = proj[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    out = proj[:, :2] / w
    return out[0] if single else out


def to_world(pt_px: Sequence[float], h: np.ndarray) -> np.ndarray:
    """Map a single pixel point (u, v) to world coordinates (X, Y) in meters."""
    return apply_homography(np.asarray(pt_px, dtype=np.float64), h)


def to_pixel(pt_m: Sequence[float], h: np.ndarray) -> np.ndarray:
    """Map a single world point (X, Y) in meters back to pixel coordinates (u, v)."""
    h_inv = np.linalg.inv(np.asarray(h, dtype=np.float64))
    return apply_homography(np.asarray(pt_m, dtype=np.float64), h_inv)


def save_calibration(
    path: str | Path,
    h: np.ndarray,
    src_points_px: Sequence[Sequence[float]],
    dst_points_m: Sequence[Sequence[float]],
    reference_source: str = "",
    image_size: tuple[int, int] | None = None,
) -> Path:
    """Persist calibration matrix and clicked point metadata as JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "src_points_px": [[float(u), float(v)] for u, v in src_points_px],
        "dst_points_m": [[float(x), float(y)] for x, y in dst_points_m],
        "reference_source": reference_source,
        "homography": [[float(val) for val in row] for row in np.asarray(h).tolist()],
    }
    if image_size is not None:
        payload["image_size"] = [int(image_size[0]), int(image_size[1])]
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved calibration to %s", out_path)
    return out_path


def load_calibration(path: str | Path) -> tuple[np.ndarray, dict]:
    """Load homography matrix (3x3 float64) and full metadata from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        h = np.asarray(data, dtype=np.float64)
        return h, {"homography": data}
    h = np.asarray(data["homography"], dtype=np.float64)
    return h, data


def check_known_distance(
    pt1_px: Sequence[float],
    pt2_px: Sequence[float],
    true_distance_m: float,
    h: np.ndarray,
) -> dict[str, float]:
    """Validate calibration error against a known real-world ground distance."""
    p1 = to_world(pt1_px, h)
    p2 = to_world(pt2_px, h)
    measured = float(np.linalg.norm(p2 - p1))
    abs_err = abs(measured - true_distance_m)
    pct_err = (abs_err / true_distance_m * 100.0) if true_distance_m > 0 else float("inf")
    return {
        "measured_m": measured,
        "true_m": float(true_distance_m),
        "abs_error_m": abs_err,
        "pct_error": pct_err,
    }


def point_in_polygon(pt: Sequence[float], polygon: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon test (works with or without Shapely/OpenCV)."""
    x, y = float(pt[0]), float(pt[1])
    poly = [(float(px), float(py)) for px, py in polygon]
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def find_zone(
    pt_m: Sequence[float],
    zones: dict[str, Sequence[Sequence[float]]],
    default: str = "unassigned",
) -> str:
    """Return the first named zone polygon containing world point (X, Y)."""
    for name, poly in zones.items():
        if point_in_polygon(pt_m, poly):
            return name
    return default


def warp_topdown_preview(
    frame_bgr: np.ndarray,
    h: np.ndarray,
    world_bounds: tuple[float, float, float, float] = (-6.0, 16.0, -4.0, 12.0),
    px_per_meter: float = 35.0,
) -> np.ndarray:
    """Warp a camera frame into a scaled top-down image for calibration verification."""
    import cv2  # type: ignore

    x_min, x_max, y_min, y_max = world_bounds
    width = int(round((x_max - x_min) * px_per_meter))
    height = int(round((y_max - y_min) * px_per_meter))
    # Map world meters to output image pixels (y inverted so +Y goes up)
    world_to_img = np.array(
        [
            [px_per_meter, 0.0, -x_min * px_per_meter],
            [0.0, -px_per_meter, y_max * px_per_meter],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    h_scaled = world_to_img @ np.asarray(h, dtype=np.float64)
    return cv2.warpPerspective(frame_bgr, h_scaled, (width, height))


def interactive_calibrate(
    video_path: str | Path,
    output_path: str | Path,
    frame_idx: int = 0,
    preview_out: str | Path | None = None,
) -> Path:
    """Open first video frame, let user click >=4 road points, and save homography."""
    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_idx} from {video_path}")

    clicked: list[tuple[float, float]] = []
    display = frame.copy()
    window = "SafeCross AI Calibration - Click >=4 ground points, press ENTER when done (R=reset, Q=quit)"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal display
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((float(x), float(y)))
            cv2.circle(display, (x, y), 6, (0, 255, 255), -1)
            cv2.putText(
                display,
                str(len(clicked)),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            if len(clicked) >= 2:
                cv2.line(
                    display,
                    tuple(map(int, clicked[-2])),
                    tuple(map(int, clicked[-1])),
                    (0, 200, 0),
                    2,
                )
            cv2.imshow(window, display)

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    cv2.imshow(window, display)

    print("Click at least 4 points on the flat road plane (e.g., corners of a zebra crossing).")
    print("Order clockwise or counter-clockwise. Press ENTER when done, R to reset, Q to cancel.")

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and len(clicked) >= 4:
            break
        if key == ord("r"):
            clicked.clear()
            display = frame.copy()
            cv2.imshow(window, display)
        elif key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Calibration cancelled by user.")

    cv2.destroyAllWindows()

    dst_pts: list[tuple[float, float]] = []
    print(f"\nEnter real-world ground coordinates (X Y in meters) for each of the {len(clicked)} points:")
    for i, (u, v) in enumerate(clicked, start=1):
        raw = input(f"  Point {i} (px {u:.0f}, {v:.0f}) -> X Y (e.g. '0 0'): ").strip()
        parts = raw.replace(",", " ").split()
        if len(parts) != 2:
            raise ValueError(f"Expected two numbers for point {i}, got: {raw!r}")
        dst_pts.append((float(parts[0]), float(parts[1])))

    ref_source = input("Reference measurement source (e.g. 'Google Maps' / 'tape measure'): ").strip()
    h = compute_homography(clicked, dst_pts, use_ransac=len(clicked) > 4)

    out_path = save_calibration(
        output_path,
        h,
        clicked,
        dst_pts,
        reference_source=ref_source,
        image_size=(frame.shape[1], frame.shape[0]),
    )

    # Reprojection sanity print
    reproj = apply_homography(clicked, h)
    errs = np.linalg.norm(reproj - np.asarray(dst_pts), axis=1)
    print(f"Saved homography to {out_path}. Mean reprojection error: {errs.mean():.4f} m")

    if preview_out is not None:
        xs = [p[0] for p in dst_pts]
        ys = [p[1] for p in dst_pts]
        pad = 6.0
        warp = warp_topdown_preview(
            frame,
            h,
            world_bounds=(min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad),
        )
        Path(preview_out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_out), warp)
        print(f"Saved top-down verification preview to {preview_out}")

    return out_path


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SafeCross AI camera-to-ground homography calibration.")
    parser.add_argument("--video", required=True, help="Path to junction video.")
    parser.add_argument("--out", default="config/calib_junction1.json", help="Output JSON path.")
    parser.add_argument("--frame", type=int, default=0, help="Frame index to display.")
    parser.add_argument(
        "--preview",
        default="results/calib_topdown_preview.png",
        help="Optional output path for top-down warped preview image.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()
    interactive_calibrate(args.video, args.out, frame_idx=args.frame, preview_out=args.preview)
