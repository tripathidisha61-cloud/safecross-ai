"""Evidence-backed, rules-based infrastructure recommendation engine.

Always presents recommendations cautiously as "suggested, based on N events"
with concrete metrics and sample evidence clip paths attached.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _sample_clips(zone_events: list[dict[str, Any]], limit: int = 3) -> list[str]:
    ordered = sorted(zone_events, key=lambda e: float(e.get("min_ttc", 99.0)))
    clips = [str(e["clip_path"]) for e in ordered if e.get("clip_path")]
    return clips[:limit]


def recommend_for_zone(
    zone_name: str,
    zone_events: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return suggested engineering/enforcement interventions for a single zone."""
    rec_cfg = cfg.get("recommendation", {})
    n = len(zone_events)
    min_n = int(rec_cfg.get("min_events_for_rec", 5))
    if n < min_n:
        return [
            {
                "zone": zone_name,
                "recommendation": "Insufficient evidence for a specific fix",
                "rationale": f"Only {n} event(s) observed (minimum {min_n} required before suggesting interventions).",
                "event_count": n,
                "priority": "Low",
                "evidence_clips": _sample_clips(zone_events),
            }
        ]

    high_speed = float(rec_cfg.get("high_speed_kmh", 30.0))
    low_ttc = float(rec_cfg.get("low_ttc_s", 1.5))
    night_thr = float(rec_cfg.get("night_share_threshold", 0.50))
    turn_thr = float(rec_cfg.get("turning_share_threshold", 0.40))
    outside_thr = float(rec_cfg.get("outside_crossing_share_threshold", 0.40))
    red_thr = float(rec_cfg.get("red_signal_share_threshold", 0.30))

    med_speed = float(np.median([float(e.get("veh_speed_kmh", 0.0)) for e in zone_events]))
    med_ttc = float(np.median([float(e.get("min_ttc", 99.0)) for e in zone_events]))
    night_events = [e for e in zone_events if e.get("is_night")]
    turn_events = [e for e in zone_events if e.get("turning")]
    outside_events = [e for e in zone_events if e.get("outside_crossing")]
    red_events = [e for e in zone_events if str(e.get("signal_state", "")).lower() == "red"]
    brake_events = [e for e in zone_events if e.get("hard_braking")]

    recs: list[dict[str, Any]] = []

    if med_speed > high_speed and med_ttc < low_ttc:
        recs.append(
            {
                "zone": zone_name,
                "recommendation": "Suggested: Raised crossing / speed breaker & advance warning signage",
                "rationale": (
                    f"Based on {n} events: median vehicle speed {med_speed:.1f} km/h (> {high_speed:.0f} km/h benchmark) "
                    f"and median TTC {med_ttc:.2f} s (< {low_ttc:.1f} s)."
                ),
                "event_count": n,
                "priority": "High",
                "evidence_clips": _sample_clips(zone_events),
            }
        )

    if (len(night_events) / n) > night_thr:
        recs.append(
            {
                "zone": zone_name,
                "recommendation": "Suggested: Improve street & crossing lighting",
                "rationale": (
                    f"Based on {n} events: {len(night_events)}/{n} ({len(night_events)/n*100:.0f}%) "
                    "occurred during dark hours (18:00-06:00)."
                ),
                "event_count": len(night_events),
                "priority": "High" if (len(night_events) / n) >= 0.7 else "Medium",
                "evidence_clips": _sample_clips(night_events),
            }
        )

    if (len(turn_events) / n) > turn_thr:
        recs.append(
            {
                "zone": zone_name,
                "recommendation": "Suggested: Protected turn phase / turn-conflict signage",
                "rationale": (
                    f"Based on {n} events: {len(turn_events)}/{n} ({len(turn_events)/n*100:.0f}%) "
                    "involved turning vehicles."
                ),
                "event_count": len(turn_events),
                "priority": "High",
                "evidence_clips": _sample_clips(turn_events),
            }
        )

    if (len(outside_events) / n) > outside_thr:
        recs.append(
            {
                "zone": zone_name,
                "recommendation": "Suggested: Relocate, widen, or extend marked crossing",
                "rationale": (
                    f"Based on {n} events: {len(outside_events)}/{n} ({len(outside_events)/n*100:.0f}%) "
                    "occurred outside marked crossing polygons."
                ),
                "event_count": len(outside_events),
                "priority": "Medium",
                "evidence_clips": _sample_clips(outside_events),
            }
        )

    if (len(red_events) / n) > red_thr:
        recs.append(
            {
                "zone": zone_name,
                "recommendation": "Suggested: Signal timing / red-light enforcement review",
                "rationale": (
                    f"Based on {n} events: {len(red_events)}/{n} ({len(red_events)/n*100:.0f}%) "
                    "occurred during a red vehicle signal state."
                ),
                "event_count": len(red_events),
                "priority": "High",
                "evidence_clips": _sample_clips(red_events),
            }
        )

    if not recs:
        note = f"Based on {n} events (median speed {med_speed:.1f} km/h, median TTC {med_ttc:.2f} s"
        if brake_events:
            note += f", {len(brake_events)} with hard braking"
        note += "), no single dominant rule triggered; conduct manual site audit of sightlines and curb geometry."
        recs.append(
            {
                "zone": zone_name,
                "recommendation": "Suggested: Manual junction audit (sightlines & curb geometry)",
                "rationale": note,
                "event_count": n,
                "priority": "Medium",
                "evidence_clips": _sample_clips(zone_events),
            }
        )

    return recs


def recommend_all_zones(events: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate recommendations for every zone present in ``events``."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        grouped.setdefault(str(ev.get("zone", "unassigned")), []).append(ev)

    all_recs: list[dict[str, Any]] = []
    for zone_name, z_events in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
        all_recs.extend(recommend_for_zone(zone_name, z_events, cfg))
    return all_recs
