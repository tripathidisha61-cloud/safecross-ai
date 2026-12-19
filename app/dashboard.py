"""SafeCross AI - Interactive Streamlit Dashboard.

Launch:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recommend import recommend_all_zones  # noqa: E402
from src.report import build_authority_report_html  # noqa: E402
from src.scoring import rank_zones, score_events, sensitivity_check  # noqa: E402
from src.validate import ablation_summary, threshold_sweep  # noqa: E402

st.set_page_config(page_title="SafeCross AI", page_icon="🚸", layout="wide")


@st.cache_data
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(p)


def main() -> None:
    st.title("🚸 SafeCross AI")
    st.caption(
        "Not a map of where people died, but a ranked list of where they will, unless something changes."
    )

    cfg_path = str(ROOT / "config" / "config.yaml")
    results_dir = ROOT / "results"
    cfg = load_config(cfg_path)

    events_df = load_csv(str(results_dir / "events.csv"))
    exposure_df = load_csv(str(results_dir / "exposure.csv"))

    if events_df.empty:
        st.warning(
            "No event data found at `results/events.csv`. Run the pipeline first:\n\n"
            "```bash\n"
            "python -m src.run_pipeline --demo-synthetic --config config/config.yaml\n"
            "# or with real video:\n"
            "python -m src.run_pipeline --video data/videos/junction1.mp4 --config config/config.yaml\n"
            "```"
        )
        return

    if "is_synthetic" in events_df.columns and events_df["is_synthetic"].astype(bool).any():
        st.info(
            "Displaying **synthetic demo data** (`is_synthetic=True`). "
            "Use this to explore the workflow; never cite synthetic numbers as real-world validation."
        )

    # Sidebar filters & live explainability sliders
    st.sidebar.header("Filters & Live Thresholds")
    videos = sorted(events_df["video"].dropna().unique().tolist())
    sel_videos = st.sidebar.multiselect("Video source", videos, default=videos)

    veh_types = sorted(events_df["veh_class"].dropna().unique().tolist())
    sel_vehs = st.sidebar.multiselect("Vehicle type", veh_types, default=veh_types)

    tod_filter = st.sidebar.radio("Time of day", ["All", "Day (06:00-18:00)", "Night (18:00-06:00)"])

    default_ttc = float(cfg.get("near_miss", {}).get("ttc_threshold", 2.0))
    default_dist = float(cfg.get("near_miss", {}).get("dist_threshold", 8.0))
    default_cpa = float(cfg.get("near_miss", {}).get("cpa_threshold", 1.5))

    st.sidebar.markdown("---")
    st.sidebar.subheader("Interactive Conflict Cutoffs")
    ttc_thr = st.sidebar.slider("TTC threshold (s)", 0.5, 4.0, default_ttc, 0.1)
    dist_thr = st.sidebar.slider("Distance threshold (m)", 2.0, 15.0, default_dist, 0.5)
    cpa_thr = st.sidebar.slider("CPA threshold (m)", 0.5, 5.0, default_cpa, 0.25)

    # Apply filters & recompute scores on the fly
    runtime_cfg = yaml.safe_load(yaml.safe_dump(cfg))
    runtime_cfg.setdefault("near_miss", {})["ttc_threshold"] = ttc_thr
    runtime_cfg["near_miss"]["dist_threshold"] = dist_thr

    filt = events_df[
        events_df["video"].isin(sel_videos)
        & events_df["veh_class"].isin(sel_vehs)
        & (events_df["min_ttc"] < ttc_thr)
        & (events_df["min_dist"] < dist_thr)
        & (events_df["d_cpa"] < cpa_thr)
    ].copy()

    records = score_events(filt.to_dict(orient="records"), runtime_cfg)
    if tod_filter.startswith("Day"):
        records = [r for r in records if not r.get("is_night")]
    elif tod_filter.startswith("Night"):
        records = [r for r in records if r.get("is_night")]

    if not records:
        st.warning("No events match the current filters/thresholds. Try relaxing the sliders.")
        return

    scored_df = pd.DataFrame(records)
    exposure_rows = exposure_df.to_dict(orient="records") if not exposure_df.empty else []
    hotspots = rank_zones(records, exposure_rows=exposure_rows, cfg=runtime_cfg)
    hotspots_df = pd.DataFrame(hotspots)
    recs = recommend_all_zones(records, runtime_cfg)

    # Peak hour
    hours = pd.to_datetime(scored_df["wall_time"], errors="coerce").dt.hour.dropna()
    peak_hour_str = f"{int(hours.mode().iloc[0]):02d}:00" if not hours.empty else "N/A"

    # Row 1: Headline KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Flagged Near-Misses", len(scored_df))
    c2.metric("Highest-Risk Zone", hotspots_df.iloc[0]["zone"])
    c3.metric("Median TTC", f"{scored_df['min_ttc'].median():.2f} s")
    peak_drac = float(scored_df["max_drac"].max()) if "max_drac" in scored_df.columns else 0.0
    c4.metric("Peak DRAC", f"{peak_drac:.1f} m/s²")
    c5.metric("Peak Hour", peak_hour_str)

    tab_overview, tab_events, tab_recs, tab_map, tab_val, tab_method = st.tabs(
        ["Hotspots & Heatmap", "Events & Video Clips", "Recommendations", "Junction Map", "Validation", "Method & Formulas"]
    )

    with tab_overview:
        left, right = st.columns([1.15, 1.0])
        with left:
            st.subheader("Ranked Hotspots")
            display_cols = [
                "rank",
                "zone",
                "events",
                "zone_score",
                "median_ttc_s",
                "median_speed_kmh",
                "pedestrian_crossings",
                "conflicts_per_100_crossings",
            ]
            available = [c for c in display_cols if c in hotspots_df.columns]
            st.dataframe(hotspots_df[available], use_container_width=True, hide_index=True)

            csv_bytes = hotspots_df.to_csv(index=False).encode("utf-8")
            b1, b2 = st.columns(2)
            with b1:
                st.download_button(
                    "Download Hotspot Report (CSV)",
                    data=csv_bytes,
                    file_name="safecross_hotspot_report.csv",
                    mime="text/csv",
                )
            with b2:
                sens = sensitivity_check(records, runtime_cfg)
                html_report = build_authority_report_html(
                    records,
                    hotspots,
                    recs,
                    runtime_cfg,
                    summary={
                        "video": ", ".join(sel_videos),
                        "is_synthetic": bool(
                            "is_synthetic" in scored_df.columns and scored_df["is_synthetic"].astype(bool).any()
                        ),
                        "sensitivity": sens,
                    },
                )
                st.download_button(
                    "Download Authority Report (HTML/PDF)",
                    data=html_report.encode("utf-8"),
                    file_name="safecross_authority_report.html",
                    mime="text/html",
                )

            sens_rows = sensitivity_check(records, runtime_cfg)
            if sens_rows:
                st.markdown("**Sensitivity Check (Top-Zone Stability)**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "TTC Threshold (s)": s["ttc_threshold_s"],
                                "Events": s["events_retained"],
                                "#1 Zone": s["top_zone"],
                                "Ranking": " > ".join(s["ranking"]),
                            }
                            for s in sens_rows
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

        with right:
            st.subheader("Top-Down Conflict Heatmap (meters)")
            fig = go.Figure()
            fig.add_trace(
                go.Histogram2dContour(
                    x=scored_df["x_m"],
                    y=scored_df["y_m"],
                    colorscale="YlOrRd",
                    opacity=0.65,
                    showscale=True,
                    colorbar=dict(title="Density"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=scored_df["x_m"],
                    y=scored_df["y_m"],
                    mode="markers",
                    marker=dict(
                        size=9,
                        color=scored_df["min_ttc"],
                        colorscale="RdYlGn",
                        reversescale=False,
                        cmin=0.0,
                        cmax=ttc_thr,
                        line=dict(color="black", width=1),
                    ),
                    text=[
                        f"Event #{r.event_id} | {r.zone}<br>TTC={r.min_ttc:.2f}s | {r.veh_class}"
                        for r in scored_df.itertuples()
                    ],
                    hoverinfo="text",
                    name="Events",
                )
            )
            # Overlay zone polygons
            for zname, poly in cfg.get("zones", {}).items():
                xs = [p[0] for p in poly] + [poly[0][0]]
                ys = [p[1] for p in poly] + [poly[0][1]]
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        line=dict(color="steelblue", width=2, dash="dash"),
                        name=zname,
                    )
                )
            fig.update_layout(
                xaxis_title="World X (m)",
                yaxis_title="World Y (m)",
                yaxis=dict(scaleanchor="x", scaleratio=1),
                height=420,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        c_bar, c_hist = st.columns(2)
        with c_bar:
            st.subheader("Conflicts by Vehicle Class & Zone")
            bar_fig = px.histogram(
                scored_df,
                x="zone",
                color="veh_class",
                barmode="stack",
                labels={"zone": "Zone", "veh_class": "Vehicle Type"},
                height=300,
            )
            st.plotly_chart(bar_fig, use_container_width=True)
        with c_hist:
            st.subheader("TTC Distribution (s)")
            ttc_hist = px.histogram(
                scored_df,
                x="min_ttc",
                nbins=10,
                labels={"min_ttc": "Minimum TTC (s)"},
                color_discrete_sequence=["#ef4444"],
                height=300,
            )
            ttc_hist.update_layout(bargap=0.08, yaxis_title="Events")
            st.plotly_chart(ttc_hist, use_container_width=True)

    with tab_events:
        st.subheader("Flagged Near-Miss Events")
        ev_cols = [
            "event_id",
            "wall_time",
            "zone",
            "veh_class",
            "min_ttc",
            "min_dist",
            "d_cpa",
            "max_drac",
            "pet_s",
            "veh_speed_kmh",
            "severity",
            "turning",
            "outside_crossing",
            "hard_braking",
            "ped_evasive_reversal",
            "evasive_action",
            "label",
            "reviewer",
        ]
        avail_ev = [c for c in ev_cols if c in scored_df.columns]
        st.dataframe(scored_df[avail_ev], use_container_width=True, hide_index=True)

        event_ids = scored_df["event_id"].tolist()
        sel_id = st.selectbox("Inspect evidence clip for Event #", event_ids)
        sel_row = scored_df[scored_df["event_id"] == sel_id].iloc[0]
        clip_path = str(sel_row.get("clip_path", "") or "")
        if clip_path and Path(clip_path).exists():
            st.video(clip_path)
        else:
            st.info(
                f"Event #{sel_id}: TTC={sel_row['min_ttc']:.2f}s, "
                f"dist={sel_row['min_dist']:.2f}m, speed={sel_row['veh_speed_kmh']:.1f} km/h. "
                "No video clip attached (synthetic mode or --no-clips was used)."
            )

        with st.expander("Manual Review & Label Event (updates results/events.csv)"):
            lc1, lc2, lc3 = st.columns([1.2, 1.2, 0.8])
            with lc1:
                new_label = st.radio(
                    "Review verdict",
                    ["", "true", "false"],
                    format_func=lambda v: {"": "Unlabelled", "true": "Confirmed near-miss", "false": "False alarm"}[v],
                    horizontal=True,
                )
            with lc2:
                reviewer_name = st.text_input("Reviewer name", value=str(sel_row.get("reviewer", "") or ""))
            with lc3:
                if st.button("Save label"):
                    full_df = pd.read_csv(results_dir / "events.csv")
                    mask = full_df["event_id"] == sel_id
                    if "label" not in full_df.columns:
                        full_df["label"] = ""
                    if "reviewer" not in full_df.columns:
                        full_df["reviewer"] = ""
                    full_df.loc[mask, "label"] = new_label
                    full_df.loc[mask, "reviewer"] = reviewer_name.strip()
                    full_df.to_csv(results_dir / "events.csv", index=False)
                    load_csv.clear()
                    st.success(f"Saved label '{new_label or 'unlabelled'}' for Event #{sel_id}.")
                    st.rerun()

        st.download_button(
            "Download Filtered Events (CSV)",
            data=scored_df.to_csv(index=False).encode("utf-8"),
            file_name="safecross_filtered_events.csv",
            mime="text/csv",
        )

    with tab_recs:
        st.subheader("Suggested Interventions (Evidence-Backed)")
        st.caption("All suggestions are heuristic rules triggered by the filtered events — review clips before acting.")
        for rec in recs:
            badge = {"High": "🔴", "Medium": "🟠", "Low": "⚪"}.get(rec["priority"], "🔵")
            with st.expander(f"{badge} [{rec['zone']}] {rec['recommendation']} (n={rec['event_count']})", expanded=True):
                st.write(rec["rationale"])
                if rec.get("evidence_clips"):
                    st.write("Sample clips:", ", ".join(f"`{c}`" for c in rec["evidence_clips"]))

    with tab_map:
        st.subheader("Junction Location Map")
        gps = cfg.get("video", {}).get("gps", {})
        if gps.get("lat") is not None and gps.get("lon") is not None:
            try:
                import folium
                from streamlit_folium import st_folium

                m = folium.Map(location=[float(gps["lat"]), float(gps["lon"])], zoom_start=17)
                top = hotspots_df.iloc[0]
                folium.CircleMarker(
                    location=[float(gps["lat"]), float(gps["lon"])],
                    radius=18,
                    color="crimson",
                    fill=True,
                    fill_opacity=0.45,
                    popup=(
                        f"<b>{gps.get('name', 'Junction')}</b><br>"
                        f"Events: {len(scored_df)}<br>"
                        f"Worst zone: {top['zone']} (score {top['zone_score']})"
                    ),
                ).add_to(m)
                st_folium(m, width=900, height=450)
            except ImportError:
                st.info("Install `folium` and `streamlit-folium` to render the interactive map.")
        else:
            st.info("Add `video.gps.lat` and `video.gps.lon` in `config/config.yaml` to enable the map.")

    with tab_val:
        st.subheader("Validation, Threshold Sweep & Ablation")
        has_labels = "label" in events_df.columns and events_df["label"].astype(str).str.lower().isin(
            ["true", "false"]
        ).any()
        if not has_labels:
            st.info(
                "No manual review labels (`true` / `false`) found in `results/events.csv` yet. "
                "Watch exported clips, fill the `label` and `reviewer` columns, and reload to compute real precision, "
                "threshold sweeps, and ablation curves. See `results/validation.md` for the protocol."
            )
        else:
            ev_list = events_df.to_dict(orient="records")
            sweep_df = pd.DataFrame(threshold_sweep(ev_list))
            abl_df = pd.DataFrame(ablation_summary(ev_list))
            st.markdown("**Threshold Sweep (TTC × Distance)**")
            st.dataframe(sweep_df, use_container_width=True, hide_index=True)
            st.markdown("**Ablation Study**")
            st.dataframe(abl_df, use_container_width=True, hide_index=True)
            if not sweep_df.empty:
                pr_fig = px.line(
                    sweep_df,
                    x="recall",
                    y="precision",
                    color="dist_threshold_m",
                    markers=True,
                    hover_data=["ttc_threshold_s", "flagged"],
                    title="Precision–Recall Curve by Distance Threshold",
                )
                st.plotly_chart(pr_fig, use_container_width=True)

    with tab_method:
        st.subheader("Transparent Formulas & Assumptions")
        st.markdown(
            """
            - **Ground-plane homography:** `[x', y', w']ᵀ = H · [u, v, 1]ᵀ`, `(X, Y) = (x'/w', y'/w')` using bottom-center box contacts (feet/wheels).
            - **Velocity estimation:** Least-squares linear regression slope over a time window in **seconds** (`velocity_window_s = 0.5 s`), invariant to camera FPS.
            - **Closing speed & edge-to-edge TTC:** `p = P_ped − P_veh`, `v = V_ped − V_veh`, `c = −(p · v) / ||p||`, `TTC = max(||p|| − (r_ped + r_veh), 0) / c` when `c > 0.1 m/s`.
            - **Closest Point of Approach (CPA):** `t* = −(p · v) / ||v||²`, `d_cpa = ||p + v · t*||` (for `t* > 0`).
            - **DRAC & PET:** `DRAC = c² / (2 · max(gap, 0.25))` (m/s²); `PET` is the minimum positive time separation where both users occupy the same conflict region.
            - **Evasive-action proxies:** Vehicle deceleration `> 3.0 m/s²` (`hard_braking`) or pedestrian heading reversal `>= 100°` over ~1 s (`ped_evasive_reversal`).
            - **Event severity:** `severity = w_ttc · max(0, 1 − TTC / TTC_thr) + w_dist · max(0, 1 − dist / dist_thr)` (default weights: `0.6 / 0.4`).
            - **Zone score & exposure rate:** `zone_score = Σ (severity × vehicle_weight × time_factor)` and `conflicts_per_100_crossings = (events / unique_ped_tracks_in_zone) × 100`.
            - **Active weights:** `truck=1.0, bus=1.0, car=0.8, motorcycle=0.6, bicycle=0.3`, `night_factor=1.2` (`18:00–06:00`).

            **Limitations & Privacy:** Single-camera homography is approximate; the two-wheeler rider-overlap rule can occasionally misclassify a pedestrian standing right next to a parked bike. This prototype is **not certified for enforcement and must not be used to issue fines**. Head/plate Gaussian blur is a **crude prototype method** — no face recognition, plate OCR, or ReID embeddings are stored.
            """
        )


if __name__ == "__main__":
    main()
