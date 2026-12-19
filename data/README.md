# Sample Video Sources & Licenses

Place junction videos in `data/videos/`. Large video files are ignored by `.gitignore`.

## Requirements for Good Footage
- Fixed, elevated, wide-angle camera (rooftop, footbridge, or CCTV pole) — avoid handheld/panning video.
- Clearly visible ground reference (e.g. a zebra crossing, lane markings, or road box) with known or measurable dimensions.
- Openly licensed (Creative Commons, Pexels, Pixabay) or self-recorded footage with permission.

## Source Log
| File | Source URL | License | Date Added | Notes |
|---|---|---|---|---|
| *(Add your real clips here)* | | | | |

## Demo Mode (Synthetic Data)
If you want to verify the pipeline and explore the dashboard before adding real CCTV footage, run:

```bash
python -m src.run_pipeline --demo-synthetic --config config/config.yaml
```

This creates a clearly labeled **synthetic** dataset (`results/events.csv`, `results/exposure.csv`, and annotated H.264/MP4 sample clips) so every feature of the dashboard can be inspected. Synthetic outputs must **never** be presented as real validation results.
