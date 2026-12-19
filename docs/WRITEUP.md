# SafeCross AI — Technical Writeup

## 1. Motivation & Sourced Statistics
- **India:** MoRTH *Road Accidents in India 2023* reports **35,221 pedestrian deaths (20.4%)** out of 1,72,890 total fatalities (2022: 32,825 / 19.5%). Source: [morth.gov.in](https://morth.gov.in/).
- **Global:** WHO *Global Status Report on Road Safety 2023* reports **1.19 million** annual road deaths, with **23% pedestrians**. Source: [who.int](https://www.who.int/teams/social-determinants-of-health/safety-and-mobility/global-status-report-on-road-safety-2023).

Traffic conflict techniques (surrogate safety measures) use frequent near-misses rather than rare crashes to diagnose unsafe road geometry proactively.

## 2. Core Pipeline & Math

### 2.1 Detection, Tracking & Rider Exclusion (`src/detect_track.py`)
- COCO classes: `person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7`.
- Larger input resolution (`imgsz: 960` or `1280`) improves small/distant pedestrian recall.
- Ground-contact point uses the bottom-center of each box: `((x1 + x2) / 2, y2)`.
- Because COCO has no `rider` class, persons overlapping a motorcycle/bicycle box (expanded upward by 35% of bike height) above `rider_overlap_threshold` (default 0.5) are excluded from pedestrian analysis.
- Tracks shorter than `min_track_frames` are dropped; gaps `<= max_gap_frames` are linearly interpolated.

### 2.2 Ground-Plane Homography (`src/calibrate.py`)
A 3×3 matrix `H` maps pixel points `(u, v)` to world meters `(X, Y)`:
`[x', y', w']^T = H · [u, v, 1]^T`, `(X, Y) = (x'/w', y'/w')`.
Validation checks included:
1. Top-down warp (`warp_topdown_preview`) — lanes should appear straight and parallel.
2. Known-distance error (`check_known_distance`) — report `%` error on an independent object (e.g. ~4.5 m car length).
3. Speed sanity check — walking pedestrians ~1.2–1.5 m/s, urban vehicles ~5–15 m/s.

### 2.3 Kinematics & Smoothing (`src/ttc.py`)
Velocity windows are defined in **seconds** (`velocity_window_s: 0.5`) rather than frames so behavior stays consistent across frame rates. Supports:
- Linear regression slope (`estimate_velocity`)
- Moving average
- Savitzky-Golay filter (`scipy.signal.savgol_filter`)

Also derives speed (`||v||`), heading (`atan2(vy, vx)`), turning flag (heading change over ~2 s), peak deceleration (`max(0, -Δv/Δt)`), and pedestrian abrupt heading reversal (`>= 100°` over ~1 s as an evasive-action proxy).

### 2.4 TTC & Closest Point of Approach (CPA)
Let `p = P_ped − P_veh`, `v = V_ped − V_veh`, `d = ||p||`:
- **Closing speed:** `c = −(p · v) / d`
- **Edge-to-edge TTC:** `TTC = max(d − (r_ped + r_veh), 0) / c` when `c > min_closing_speed`
- **CPA time & separation:** `t* = −(p · v) / ||v||²`, `d_cpa = ||p + v · t*||` (for `t* > 0`)

A frame-level conflict requires:
`TTC < ttc_threshold`, `dist < dist_threshold`, `d_cpa < cpa_threshold`, and `veh_speed > min_vehicle_speed`.

### 2.5 Event Consolidation & Clip Export (`src/events.py`)
Per-pair state machine with `min_duration_s` (0.3 s), hysteresis `close_gap_s` (1.0 s), and `cooldown_s` (3.0 s). Exports rolling `clip_pre_s` before and `clip_post_s` after frames, draws boxes/IDs/connecting line/TTC HUD, applies optional Gaussian privacy blur, and re-encodes via `ffmpeg` (`libx264`, `yuv420p`) when available.

### 2.6 Scoring, Exposure Normalization & Sensitivity (`src/scoring.py`)
- `severity = 0.6 * max(0, 1 − min_ttc / ttc_thr) + 0.4 * max(0, 1 − min_dist / dist_thr)`
- `zone_score = Σ (severity_i × vehicle_weight_i × time_factor_i)`
- `conflicts_per_100_crossings = (events / unique_ped_tracks_in_zone) × 100`
- Sensitivity check verifies whether the top-ranked zone remains stable when `ttc_threshold` shifts by ±0.25 s.

## 3. Known Pitfalls & Mitigations
| Problem | Mitigation in SafeCross AI |
|---|---|
| Jitter spikes velocity | Time-window regression / Savitzky-Golay smoothing |
| Parked cars trigger alerts | `min_vehicle_speed` + `stationary_speed_ms` filters |
| Riders flagged as pedestrians | Two-wheeler box-overlap exclusion |
| One encounter creates dozens of rows | State machine with hysteresis & cooldown |
| Browser won't play OpenCV `mp4v` | Automatic `ffmpeg` H.264 re-encode when installed |
| Busy crossings look unfairly worse | Exposure-normalized rate per 100 crossings |

## 4. Privacy, Limitations & Roadmap
- **Privacy:** No face recognition, plate OCR, or ReID embeddings stored; clips blur head and plate regions using Gaussian blur (a **crude prototype method**).
- **Limitations:** Flat-plane single-camera approximation, small validation sample, heuristic weights, occlusion/low-light degradation, rider-overlap rule may occasionally misclassify a pedestrian standing right next to a parked bike, and prototype **not certified for enforcement (do not use to issue fines)**.
- **Roadmap:** Live RTSP ingestion, automated lane-marking calibration, night/rain robustness, crash-record correlation, PDF report export.
