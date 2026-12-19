"""Validation metrics: Precision/Recall/F1, event matching, Cohen's kappa, and threshold sweeps."""

from __future__ import annotations

from typing import Any, Sequence


def compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute precision, recall, and F1 score safely."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def match_events_to_ground_truth(
    predicted_times_s: Sequence[float],
    ground_truth_times_s: Sequence[float],
    tolerance_s: float = 2.0,
) -> dict[str, float]:
    """Greedy one-to-one event matching within ``+-tolerance_s`` window."""
    preds = sorted(float(t) for t in predicted_times_s)
    gts = sorted(float(t) for t in ground_truth_times_s)
    matched_gt: set[int] = set()
    tp = 0
    for pt in preds:
        best_idx = None
        best_diff = tolerance_s + 1e-9
        for idx, gt in enumerate(gts):
            if idx in matched_gt:
                continue
            diff = abs(pt - gt)
            if diff <= tolerance_s and diff < best_diff:
                best_diff = diff
                best_idx = idx
        if best_idx is not None:
            matched_gt.add(best_idx)
            tp += 1
    fp = len(preds) - tp
    fn = len(gts) - tp
    return compute_prf(tp, fp, fn)


def cohens_kappa(labels_a: Sequence[bool | int | str], labels_b: Sequence[bool | int | str]) -> float:
    """Compute Cohen's kappa inter-rater agreement for binary labels."""
    if len(labels_a) != len(labels_b) or len(labels_a) == 0:
        raise ValueError("Label sequences must be non-empty and equal length.")

    def _norm(val: bool | int | str) -> int:
        if isinstance(val, bool):
            return 1 if val else 0
        if isinstance(val, (int, float)):
            return 1 if val != 0 else 0
        return 1 if str(val).strip().lower() in ("true", "yes", "1", "confirmed", "tp") else 0

    a = [_norm(x) for x in labels_a]
    b = [_norm(x) for x in labels_b]
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa1 = sum(a) / n
    pb1 = sum(b) / n
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def threshold_sweep(
    events: list[dict[str, Any]],
    ttc_thresholds: Sequence[float] = (1.5, 2.0, 2.5, 3.0),
    dist_thresholds: Sequence[float] = (6.0, 8.0, 10.0),
    cpa_threshold: float | None = 1.5,
) -> list[dict[str, Any]]:
    """Evaluate precision/recall across TTC and distance thresholds on manually labelled events.

    Events must carry ``label`` in ``{"true", "false"}``. Unlabelled rows are excluded
    from precision calculation so no numbers are ever guessed.
    """
    labelled = [
        e for e in events if str(e.get("label", "")).strip().lower() in ("true", "false")
    ]
    total_true = sum(1 for e in labelled if str(e["label"]).strip().lower() == "true")

    rows: list[dict[str, Any]] = []
    for ttc_thr in ttc_thresholds:
        for dist_thr in dist_thresholds:
            flagged = [
                e
                for e in labelled
                if float(e["min_ttc"]) < ttc_thr
                and float(e["min_dist"]) < dist_thr
                and (cpa_threshold is None or float(e.get("d_cpa", 0.0)) < cpa_threshold)
            ]
            tp = sum(1 for e in flagged if str(e["label"]).strip().lower() == "true")
            fp = len(flagged) - tp
            fn = total_true - tp
            m = compute_prf(tp, fp, fn)
            rows.append(
                {
                    "ttc_threshold_s": float(ttc_thr),
                    "dist_threshold_m": float(dist_thr),
                    "cpa_threshold_m": cpa_threshold,
                    "flagged": len(flagged),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                }
            )
    return rows


def ablation_summary(
    events: list[dict[str, Any]],
    ttc_thr: float = 2.0,
    dist_thr: float = 8.0,
    cpa_thr: float = 1.5,
    min_speed_kmh: float = 5.4,
) -> list[dict[str, Any]]:
    """Compare flagged count and precision across progressively stricter filters."""
    labelled = [
        e for e in events if str(e.get("label", "")).strip().lower() in ("true", "false")
    ]
    configs = [
        ("TTC only", lambda e: float(e["min_ttc"]) < ttc_thr),
        (
            "TTC + Distance",
            lambda e: float(e["min_ttc"]) < ttc_thr and float(e["min_dist"]) < dist_thr,
        ),
        (
            "TTC + Distance + CPA",
            lambda e: float(e["min_ttc"]) < ttc_thr
            and float(e["min_dist"]) < dist_thr
            and float(e.get("d_cpa", 0.0)) < cpa_thr,
        ),
        (
            "TTC + Distance + CPA + Speed filter",
            lambda e: float(e["min_ttc"]) < ttc_thr
            and float(e["min_dist"]) < dist_thr
            and float(e.get("d_cpa", 0.0)) < cpa_thr
            and float(e.get("veh_speed_kmh", 0.0)) > min_speed_kmh,
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, pred in configs:
        flagged = [e for e in labelled if pred(e)]
        tp = sum(1 for e in flagged if str(e["label"]).strip().lower() == "true")
        prec = tp / len(flagged) if flagged else 0.0
        rows.append(
            {
                "variant": name,
                "flagged": len(flagged),
                "tp": tp,
                "fp": len(flagged) - tp,
                "precision": round(prec, 4),
            }
        )
    return rows


def _run_cli() -> None:
    """CLI to compute validation metrics, threshold sweep, ablation, and Cohen's kappa."""
    import argparse
    import csv
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="SafeCross AI validation metrics CLI.")
    parser.add_argument("--events", default="results/events.csv", help="Path to events CSV.")
    parser.add_argument(
        "--ground-truth",
        default=None,
        help="Optional CSV containing a 't_min' column of manually observed true near-miss timestamps.",
    )
    parser.add_argument("--tolerance-s", type=float, default=2.0, help="Timestamp match window (s).")
    parser.add_argument(
        "--kappa-col",
        default=None,
        help="Optional second-reviewer label column in events CSV for Cohen's kappa.",
    )
    args = parser.parse_args()

    with Path(args.events).open("r", encoding="utf-8") as f:
        events = list(csv.DictReader(f))

    report: dict[str, Any] = {"events_file": args.events, "total_events": len(events)}
    if args.ground_truth:
        with Path(args.ground_truth).open("r", encoding="utf-8") as f:
            gt_rows = list(csv.DictReader(f))
        pred_ts = [float(e["t_min"]) for e in events if e.get("t_min")]
        gt_ts = [float(g["t_min"]) for g in gt_rows if g.get("t_min")]
        report["recall_match"] = match_events_to_ground_truth(pred_ts, gt_ts, tolerance_s=args.tolerance_s)

    labelled = [e for e in events if str(e.get("label", "")).strip().lower() in ("true", "false")]
    if labelled:
        report["labelled_count"] = len(labelled)
        report["threshold_sweep"] = threshold_sweep(labelled)
        report["ablation"] = ablation_summary(labelled)
        if args.kappa_col:
            pairs = [
                (e["label"], e[args.kappa_col])
                for e in labelled
                if str(e.get(args.kappa_col, "")).strip().lower() in ("true", "false")
            ]
            if pairs:
                report["cohens_kappa"] = cohens_kappa([a for a, _ in pairs], [b for _, b in pairs])
    else:
        report["note"] = "No manual 'label' values ('true'/'false') found yet; fill them after reviewing clips."

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    _run_cli()
