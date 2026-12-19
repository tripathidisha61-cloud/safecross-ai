"""Zone polygon membership, ROI filtering, and marked-crossing helpers.

Kept as a dedicated module matching the SafeCross AI report architecture;
re-exports polygon geometry primitives from ``src.calibrate`` so all callers
share one consistent implementation.
"""

from __future__ import annotations

from typing import Sequence

from src.calibrate import find_zone, point_in_polygon


def in_roi(pt_m: Sequence[float], roi_polygon: Sequence[Sequence[float]] | None) -> bool:
    """Return True if ``pt_m`` lies inside the calibrated analysis ROI (or no ROI is set)."""
    if not roi_polygon:
        return True
    return point_in_polygon(pt_m, roi_polygon)


def is_outside_marked_crossing(
    pt_m: Sequence[float],
    zones: dict[str, Sequence[Sequence[float]]],
    marked_crossings: Sequence[str],
    road_polygon: Sequence[Sequence[float]] | None = None,
) -> bool:
    """Return True when a pedestrian is on the road polygon but outside all marked crossings."""
    if not marked_crossings:
        return False
    if road_polygon and not point_in_polygon(pt_m, road_polygon):
        return False
    for name in marked_crossings:
        poly = zones.get(name)
        if poly and point_in_polygon(pt_m, poly):
            return False
    return True


__all__ = ["find_zone", "in_roi", "is_outside_marked_crossing", "point_in_polygon"]
