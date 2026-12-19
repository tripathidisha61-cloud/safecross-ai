"""Unit tests for homography calibration, inverse mapping, and polygon helpers."""

import numpy as np

from src.calibrate import (
    check_known_distance,
    compute_homography,
    find_zone,
    point_in_polygon,
    to_pixel,
    to_world,
)


def test_homography_round_trip():
    src = [[412, 580], [905, 566], [1010, 700], [330, 720]]
    dst = [[0, 0], [6, 0], [6, 3], [0, 3]]
    h = compute_homography(src, dst)
    for px, w_expected in zip(src, dst):
        w_got = to_world(px, h)
        assert np.allclose(w_got, w_expected, atol=1e-2)
        px_back = to_pixel(w_got, h)
        assert np.allclose(px_back, px, atol=0.5)


def test_known_distance_check():
    src = [[0, 0], [600, 0], [600, 300], [0, 300]]
    dst = [[0, 0], [6, 0], [6, 3], [0, 3]]
    h = compute_homography(src, dst)
    res = check_known_distance([0, 0], [450, 0], true_distance_m=4.5, h=h)
    assert res["pct_error"] < 1e-3


def test_point_in_polygon_and_find_zone():
    zones = {
        "crossing_A": [[0, 0], [6, 0], [6, 3], [0, 3]],
        "midblock": [[6, 0], [14, 0], [14, 3], [6, 3]],
    }
    assert point_in_polygon((2.0, 1.5), zones["crossing_A"]) is True
    assert point_in_polygon((10.0, 1.5), zones["crossing_A"]) is False
    assert find_zone((2.0, 1.5), zones) == "crossing_A"
    assert find_zone((10.0, 1.5), zones) == "midblock"
    assert find_zone((20.0, 20.0), zones) == "unassigned"
