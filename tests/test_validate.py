"""Unit tests for validation metrics, matching, Cohen's kappa, sweep, and ablation."""

from src.validate import (
    ablation_summary,
    cohens_kappa,
    compute_prf,
    match_events_to_ground_truth,
    threshold_sweep,
)


def test_prf_and_event_matching():
    m = compute_prf(tp=7, fp=3, fn=3)
    assert m["precision"] == 0.7
    assert m["recall"] == 0.7
    assert m["f1"] == 0.7

    res = match_events_to_ground_truth([10.0, 25.0, 50.0], [11.2, 26.5, 80.0], tolerance_s=2.0)
    assert res["tp"] == 2.0
    assert res["fp"] == 1.0
    assert res["fn"] == 1.0


def test_cohens_kappa():
    assert cohens_kappa(["true", "true", "false", "false"], ["true", "true", "false", "false"]) == 1.0
    k = cohens_kappa(["true", "true", "false", "false"], ["true", "false", "true", "false"])
    assert k == 0.0


def test_threshold_sweep_and_ablation():
    events = [
        {"min_ttc": 1.1, "min_dist": 4.0, "d_cpa": 0.8, "veh_speed_kmh": 30.0, "label": "true"},
        {"min_ttc": 1.4, "min_dist": 5.5, "d_cpa": 1.2, "veh_speed_kmh": 22.0, "label": "true"},
        {"min_ttc": 1.6, "min_dist": 7.5, "d_cpa": 3.5, "veh_speed_kmh": 20.0, "label": "false"},
        {"min_ttc": 1.2, "min_dist": 3.0, "d_cpa": 0.5, "veh_speed_kmh": 2.0, "label": "false"},
    ]
    sweep = threshold_sweep(events, ttc_thresholds=(1.5, 2.0), dist_thresholds=(6.0, 8.0), cpa_threshold=1.5)
    assert len(sweep) == 4
    strict = [r for r in sweep if r["ttc_threshold_s"] == 1.5 and r["dist_threshold_m"] == 6.0][0]
    assert strict["tp"] == 2
    assert strict["fp"] == 1

    abl = ablation_summary(events, ttc_thr=2.0, dist_thr=8.0, cpa_thr=1.5, min_speed_kmh=5.4)
    assert abl[-1]["precision"] == 1.0
    assert abl[-1]["fp"] == 0
