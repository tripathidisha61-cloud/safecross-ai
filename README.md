# 🚸 SafeCross AI

### Find the crossing that will hurt someone, before it does.

> **Hackathon theme:** Road Safety  
> **Track:** Software-only, AI for preventive road safety  
> **Writeup:** [`docs/WRITEUP.md`](docs/WRITEUP.md) · **Validation protocol:** [`results/validation.md`](results/validation.md)

---

## 1. The problem

Pedestrians are among the most vulnerable road users, yet we judge a crossing dangerous only **after** someone is hit.

- **India (MoRTH, *Road Accidents in India 2023*):** Pedestrians accounted for **35,221 deaths (20.4%)** out of 1,72,890 total road accident fatalities (up from 32,825 / 19.5% in 2022). Source: [Ministry of Road Transport and Highways (MoRTH)](https://morth.gov.in/).
- **Global (WHO, *Global Status Report on Road Safety 2023*):** Out of an estimated **1.19 million** annual road traffic deaths worldwide, **23% are pedestrians** (~274,000 deaths). Source: [World Health Organization (WHO)](https://www.who.int/teams/social-determinants-of-health/safety-and-mobility/global-status-report-on-road-safety-2023).

For every collision, there are many **near-misses**: a pedestrian jumps back, a driver brakes late, a bike swerves. Traffic-safety research calls these **surrogate safety measures** — they share the same root causes as crashes (poor design, high speed, low visibility) but leave no record.

**The gap:** there is no low-cost software tool that turns *existing* CCTV footage into a ranked list of dangerous crossings and tells authorities what to fix.

---

## 2. Our idea

**SafeCross AI watches junction video, detects dangerous pedestrian-vehicle interactions, and turns them into an evidence-backed repair list.**

1. **Detects & tracks** pedestrians and vehicles over time using pretrained YOLOv8 + ByteTrack/BoT-SORT.
2. **Measures** how close each pair came to colliding using **time-to-collision (TTC)** and **closest point of approach (CPA)** in calibrated ground-plane meters.
3. **Ranks & recommends** crossings and zones using an explainable, exposure-normalized formula and a rules engine with video evidence attached.

> *"Not a map of where people died, but a ranked list of where they will, unless something changes."*

---

## 3. Why this is different

| Typical road-safety project | SafeCross AI |
|---|---|
| Reacts after a crash | Acts on near-misses, **before** a crash |
| Needs new hardware or sensors | Works on footage cities **already have** |
| Outputs a vague "risk score" | Outputs a **ranked fix list with video evidence** |
| Black-box AI | **Explainable**: every flag shows TTC, distance, CPA, and clip |
| Driver-focused | **Pedestrian-focused**, the most exposed group |

---

## 4. How it works

```mermaid
flowchart LR
    A[Junction video] --> B[Detection<br/>YOLOv8]
    B --> C[Tracking<br/>ByteTrack / BoT-SORT]
    C --> D[Calibration<br/>Homography px → m]
    D --> E[Near-miss engine<br/>TTC + CPA + Distance]
    E --> F[Event store<br/>State machine + Clips]
    F --> G[Hotspot scoring<br/>+ Exposure rate]
    G --> H[Rules engine<br/>Recommendations]
    H --> I[Streamlit dashboard]
```

Key technical highlights (full equations in [`docs/WRITEUP.md`](docs/WRITEUP.md)):
- **Rider-overlap filtering (`src/detect_track.py`):** Excludes motorcyclists/cyclists whose boxes heavily overlap a two-wheeler box so they are not miscounted as pedestrians.
- **Ground-plane homography (`src/calibrate.py`):** Uses bottom-center foot/wheel contact points, supports `>=4` clicked points with RANSAC, inverse mapping, top-down warp preview, and known-distance error checks.
- **FPS-independent kinematics & surrogate safety measures (`src/ttc.py`):** Time-window regression / Savitzky-Golay smoothing, edge-to-edge vehicle/pedestrian radii, **TTC**, **DRAC** (Deceleration Rate to Avoid Collision), **CPA** (`d_cpa`), and **PET** (Post-Encroachment Time).
- **Event state machine & privacy clips (`src/events.py`):** Hysteresis, min duration, cooldown, rolling pre/post buffer, optional Gaussian blur on upper person / lower vehicle boxes, and ffmpeg H.264 re-encoding for browser playback.
- **Transparent scoring & exposure normalization (`src/scoring.py`):** Reports both raw zone harm score and conflicts per 100 unique pedestrian crossings, plus threshold sensitivity checks.
- **Authority-ready reports (`src/report.py`):** Auto-generates a vector `results/junction_map.svg` and a printable `results/authority_report.html` (Print → Save as PDF) with KPIs, hotspots, sensitivity check, and recommendations.
- **In-app manual review & validation CLI (`src/validate.py`, `app/dashboard.py`):** Label clips directly inside the dashboard (`true` / `false`), then run `python -m src.validate --events results/events.csv [--ground-truth gt.csv] [--kappa-col reviewer_b]` for precision/recall/F1, Cohen's kappa, threshold sweeps, and ablation tables.
- **Automated CI (`.github/workflows/ci.yml`):** Runs syntax checks, unit tests, and the synthetic pipeline smoke test on every push.

---

## 5. Tech stack

Python 3.10+, Ultralytics YOLOv8, OpenCV, NumPy, SciPy, Shapely, pandas, Plotly, Folium, Streamlit, PyYAML, pytest, ffmpeg (optional, for browser-playable H.264 clips).

---

## 6. Quick start

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate            # Windows (or: source venv/bin/activate on Linux/macOS)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Optional smoke test using clearly labeled synthetic trajectories
python -m src.run_pipeline --demo-synthetic --config config/config.yaml

# 4. Run on real CCTV footage:
#    a) Put video in data/videos/ (see data/README.md)
#    b) Calibrate once per camera view (click >=4 ground points)
python -m src.calibrate --video data/videos/junction1.mp4 --out config/calib_junction1.json
#    c) Run pipeline
python -m src.run_pipeline --video data/videos/junction1.mp4 --config config/config.yaml

# 5. Launch the interactive dashboard
streamlit run app/dashboard.py

# 6. Run unit tests
pytest
```

---

## 7. Repository structure

```text
safecross-ai/
├── README.md
├── LICENSE
├── requirements.txt
├── config/
│   ├── config.yaml            # Thresholds, weights, zones, ROI, privacy flags
│   └── calib_junction1.json   # Sample homography matrix (replace with real calibration)
├── data/
│   ├── README.md              # Video source & license log
│   └── videos/
├── src/
│   ├── calibrate.py           # Homography, top-down warp, known-distance check, polygons
│   ├── zones.py               # Zone polygons, ROI membership & outside-crossing helpers
│   ├── detect_track.py        # YOLOv8 + tracker, rider-overlap exclusion, interpolation
│   ├── ttc.py                 # Smoothing, velocity/decel/reversal, TTC/CPA/DRAC/PET math
│   ├── events.py              # State machine, CSV export, rolling buffer & privacy blur
│   ├── scoring.py             # Severity, zone ranking, exposure rate, sensitivity
│   ├── recommend.py           # Rules engine with cautious, evidence-backed wording
│   ├── report.py              # Vector SVG junction map & printable HTML/PDF Authority Report
│   ├── build_web_app.py       # Zero-dependency interactive HTML/JS dashboard builder
│   ├── validate.py            # Precision/Recall/F1, Cohen's kappa, sweep, ablation & CLI
│   ├── demo_data.py           # Synthetic smoke-test trajectory generator
│   └── run_pipeline.py        # End-to-end CLI
├── app/
│   └── dashboard.py           # Streamlit UI with live TTC/dist/CPA sliders
├── tests/
│   ├── test_ttc.py
│   ├── test_calibrate.py
│   ├── test_scoring_rec.py
│   └── test_validate.py
├── results/
│   ├── clips/
│   └── validation.md          # Honest manual-review template
└── docs/
    ├── WRITEUP.md             # Full technical methodology
    └── images/
```

---

## 8. Validation

Real-footage metrics must **only** be populated after reviewing real clips by hand. See [`results/validation.md`](results/validation.md) for the exact labeling protocol, threshold sweep table, ablation table, and Cohen's kappa workflow.

> ⚠️ Do **not** paste synthetic demo counts into the real validation table.

---

## 9. Limitations & Ethics

- **Approximate calibration:** Single-camera homography assumes a flat ground plane; error grows with distance from reference points.
- **Heuristic thresholds & weights:** Must be calibrated to local sites and checked against real crash records before operational use.
- **Rider-overlap limitation:** Because COCO has no `rider` class, the box-overlap rule can occasionally misclassify a pedestrian standing right next to a parked bike.
- **Occlusion & low light:** Crowds and night glare cause ID switches and missed detections.
- **Prototype, not for enforcement:** Not certified for enforcement use and **must not be used to issue fines**.
- **Safety analysis, not surveillance:** No face recognition, no license-plate OCR, no ReID embeddings stored; clips blur upper person and lower vehicle regions as a **crude prototype privacy method**.

---

## 10. Credits & Licenses

- **Code license:** MIT (see [`LICENSE`](LICENSE))
- **Model:** Ultralytics YOLOv8 (AGPL-3.0; verify licensing before commercial deployment)
- **Statistics:** MoRTH *Road Accidents in India 2023* · WHO *Global Status Report on Road Safety 2023*
