# SafeCross AI — Validation Log

> **Integrity rule:** Fill this table using **real CCTV footage reviewed manually** only. Do **not** insert synthetic `--demo-synthetic` numbers here.

## Labeling Protocol
- **Definition of a confirmed near-miss:** A pedestrian-vehicle interaction where the edge-to-edge gap drops below ~2 m **and** at least one party performs visible evasive action (braking, swerving, stopping, or stepping back).
- **Recall ground-truth pass:** Watch the full raw video *before* inspecting system flags and record timestamps of all true near-misses. Match predicted events within `±2.0 s` using `src.validate.match_events_to_ground_truth`.
- **Inter-rater agreement:** Have two reviewers independently label flagged clips and compute Cohen's kappa with `src.validate.cohens_kappa`.

## Results by Clip
| Clip | Duration | Events Flagged | Confirmed (TP) | False Alarms (FP) | Missed (FN) | Precision | Recall |
|---|---|---|---|---|---|---|---|
| *(clip 1)* | | | | | | | |
| *(clip 2)* | | | | | | | |
| **Total** | | | | | | | |

## Threshold Sweep
| TTC thr (s) | Dist thr (m) | CPA thr (m) | Flagged | TP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 1.5 | 6.0 | 1.5 | | | | | |
| 2.0 | 8.0 | 1.5 | | | | | |
| 3.0 | 10.0 | 1.5 | | | | | |

## Component Checks
- **Calibration error (%):** *(measure against known ground length, e.g., ~4.5 m parked car)*
- **Tracker comparison (ByteTrack vs BoT-SORT ID switches):** *(record count on one clip)*
- **Hardware & processing FPS:** *(copy from `results/run_summary.json`)*

## Failure Cases (Honest Examples)
- *(Document specific false alarms / missed events: tracker ID swap, occlusion behind bus, parked car, far-field calibration drift, low-light glare, etc.)*
