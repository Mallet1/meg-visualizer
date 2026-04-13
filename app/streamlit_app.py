"""
MEG Seizure Explorer — seizure-focused MEG exploratory tool.
Load FIF or demo data, sliding windows, heuristic features, ranking,
comparison workflow, time–frequency, topomap, 3D sensors, spatial dynamics, and export.
"""

import sys
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
import mne

from src.io_utils import load_fif
from src.demo_data import make_demo_raw
from src.windowing import sliding_windows
from src.features import build_feature_table
from src.scoring import add_suspiciousness_score
from src.embedding import compute_embedding
from src.metadata import get_metadata, format_metadata_summary
from src.plots import (
    plot_raw_window,
    plot_psd,
    plot_embedding,
    plot_spectrogram,
    compute_topomap_data,
    compute_sensor_activity_3d,
    plot_topomap_plotly,
    plot_sensors_3d_plotly,
    prepare_spatial_source,
    compute_spatial_frame_values,
    spatial_topomap_value_limits,
    psd_topomap_value_limits,
)
from src.methods import METHODS_SECTION

# Passed explicitly so Streamlit does not route Plotly options through deprecated **kwargs.
_PLOTLY_CONFIG = {"displayModeBar": True, "scrollZoom": True, "responsive": True}


def _frame_and_time_slider(key_prefix: str, start_s: float, end_s: float, sfreq: float) -> tuple:
    """Frame length + time handle within [start_s, end_s], matching Spatial dynamics tab."""
    win_dur = end_s - start_s
    frame_ms_choice = st.select_slider(
        "Frame length (analysis window around the time handle)",
        options=[50, 100, 200, 500],
        value=100,
        key=f"{key_prefix}_frame_ms",
    )
    frame_sec = frame_ms_choice / 1000.0
    min_half = max(2.0 / sfreq, 1e-4)
    if frame_sec >= win_dur:
        frame_sec = max(min_half * 4, win_dur * 0.25)
        st.caption(
            f"The selected analysis window is shorter than the requested frame; using **{frame_sec * 1000:.0f} ms** frames instead."
        )
    frame_sec = min(frame_sec, max(win_dur - 2 * min_half, min_half * 4))

    t_lo = start_s + frame_sec / 2.0
    t_hi = end_s - frame_sec / 2.0
    if t_hi <= t_lo:
        st.caption(
            "Window is very short relative to the frame length; the plot uses a single centered time (drag has no effect)."
        )
        t_center_val = (start_s + end_s) / 2.0
    else:
        step = max(0.01, win_dur / 200.0)
        mid = (t_lo + t_hi) / 2.0
        t_center_val = st.slider(
            "Time (s) within the selected window — drag to see pattern evolve",
            min_value=float(t_lo),
            max_value=float(t_hi),
            value=float(mid),
            step=float(step),
            key=f"{key_prefix}_time_slider",
        )
    return frame_sec, t_center_val


def _frame_and_time_slider_psd(key_prefix: str, start_s: float, end_s: float, sfreq: float) -> tuple:
    """
    Same pattern as _frame_and_time_slider, but frame presets are longer: Welch PSD in a band
    (e.g. 4–8 Hz) needs enough samples for frequency resolution; sub-~250 ms segments often fail.
    """
    win_dur = end_s - start_s
    frame_ms_choice = st.select_slider(
        "Frame length (analysis window around the time handle)",
        options=[500, 1000, 2000, 4000],
        value=1000,
        key=f"{key_prefix}_frame_ms",
    )
    frame_sec = frame_ms_choice / 1000.0
    min_half = max(2.0 / sfreq, 1e-4)
    if frame_sec >= win_dur:
        frame_sec = max(min_half * 4, win_dur * 0.25)
        st.caption(
            f"The selected analysis window is shorter than the requested frame; using **{frame_sec * 1000:.0f} ms** frames instead."
        )
    frame_sec = min(frame_sec, max(win_dur - 2 * min_half, min_half * 4))

    t_lo = start_s + frame_sec / 2.0
    t_hi = end_s - frame_sec / 2.0
    if t_hi <= t_lo:
        st.caption(
            "Window is very short relative to the frame length; the plot uses a single centered time (drag has no effect)."
        )
        t_center_val = (start_s + end_s) / 2.0
    else:
        step = max(0.01, win_dur / 200.0)
        mid = (t_lo + t_hi) / 2.0
        t_center_val = st.slider(
            "Time (s) within the selected window — drag to see pattern evolve",
            min_value=float(t_lo),
            max_value=float(t_hi),
            value=float(mid),
            step=float(step),
            key=f"{key_prefix}_time_slider",
        )
    return frame_sec, t_center_val


def _get_raw_and_name():
    demo = st.session_state.get("demo_mode", True)
    if demo:
        dur = st.session_state.get("demo_duration_sec", 120.0)
        raw = make_demo_raw(duration_sec=dur)
        return raw, "Demo (synthetic)"
    upload = st.session_state.get("uploaded_file")
    path = st.session_state.get("file_path", "").strip()
    if upload is not None:
        try:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".fif", delete=False) as f:
                f.write(upload.getvalue())
                p = f.name
            raw, err = load_fif(p)
            Path(p).unlink(missing_ok=True)
            if err:
                return None, None
            return raw, upload.name
        except Exception as e:
            st.session_state["load_error"] = str(e)
            return None, None
    if path:
        # Resolve relative paths against project root so paths like data/meg_data/... work
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        path = str(p.resolve())
        raw, err = load_fif(path)
        if err:
            st.session_state["load_error"] = err
            return None, None
        return raw, Path(path).name
    return None, None


def _run_pipeline(raw, window_sec: float, step_sec: float):
    data = raw.get_data()
    n_times = data.shape[1]
    sfreq = raw.info["sfreq"]
    windows = sliding_windows(n_times, sfreq, window_sec, step_sec)
    if not windows:
        return [], pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    feature_df = build_feature_table(data, sfreq, windows)
    scored_df = add_suspiciousness_score(feature_df)
    embedding_df = compute_embedding(scored_df)
    return windows, feature_df, scored_df, embedding_df


# ----- Page config -----
st.set_page_config(page_title="MEG Seizure Explorer", layout="wide", initial_sidebar_state="expanded")

# ----- Sidebar -----
st.sidebar.title("MEG Seizure Explorer")
st.sidebar.caption("Seizure-focused exploratory MEG visualization")
st.sidebar.markdown("Load a FIF file or use **Demo mode** (no file required).")

demo_mode = st.sidebar.checkbox("Demo mode (synthetic data)", value=True, key="demo_mode")
if demo_mode:
    st.sidebar.number_input("Demo duration (s)", min_value=30.0, max_value=600.0, value=120.0, step=10.0, key="demo_duration_sec")
else:
    st.sidebar.file_uploader("FIF file", type=["fif"], key="uploaded_file")
    st.sidebar.text_input("Or path to FIF file", key="file_path", placeholder="/path/to/file_raw_tsss.fif")

st.sidebar.subheader("Window settings")
window_sec = st.sidebar.number_input("Window length (s)", min_value=5.0, max_value=120.0, value=20.0, step=5.0)
step_sec = st.sidebar.number_input("Step (s)", min_value=1.0, max_value=60.0, value=10.0, step=1.0)
max_chs_traces = st.sidebar.number_input("Max channels in trace plot", min_value=5, max_value=100, value=24, step=2)

# ----- Resolve data -----
load_error = st.session_state.get("load_error", None)
if load_error and not demo_mode:
    st.sidebar.error(load_error)
if "load_error" in st.session_state and demo_mode:
    del st.session_state["load_error"]

raw, name = _get_raw_and_name()
if raw is None and not demo_mode:
    err = st.session_state.get("load_error")
    if err:
        st.error(err)
    st.info("Upload a FIF file or enter a path, or enable Demo mode.")
    st.stop()
if raw is None:
    st.stop()

# ----- Pipeline -----
windows, feature_df, scored_df, embedding_df = _run_pipeline(raw, window_sec, step_sec)
if not windows:
    st.warning("No windows produced. Increase window length or check data duration.")
    st.stop()

# ----- Window selection -----
rank_to_idx = scored_df.set_index("rank")["window_idx"].to_dict()
max_rank = int(scored_df["rank"].max())
ranks = list(range(1, max_rank + 1))

st.sidebar.subheader("Window selection")
rank_suspicious = st.sidebar.selectbox(
    "Suspicious window (rank 1 = highest score)",
    options=ranks,
    index=0,
    key="rank_suspicious",
)
rank_comparison = st.sidebar.selectbox(
    "Comparison / baseline window",
    options=ranks,
    index=min(len(ranks) - 1, 1),
    key="rank_comparison",
)

selected_idx = int(rank_to_idx.get(rank_suspicious, 0))
comparison_idx = int(rank_to_idx.get(rank_comparison, 0))
start_s, end_s = windows[selected_idx][2], windows[selected_idx][3]
start_c, end_c = windows[comparison_idx][2], windows[comparison_idx][3]
# Clamp to valid time range (MNE crop requires tmax <= raw.times[-1])
max_t = float(raw.times[-1])
end_s = min(end_s, max_t)
end_c = min(end_c, max_t)
meta = get_metadata(raw, filename=name)

# ----- Tabs -----
tab_overview, tab_compare, tab_raw, tab_spectral, tab_tf, tab_topomap, tab_3d, tab_spatial, tab_embed = st.tabs([
    "Overview",
    "Compare windows",
    "Raw traces",
    "Spectral",
    "Time–frequency",
    "Topomap",
    "3D sensors",
    "Spatial dynamics",
    "Embedding",
])

# ----- Overview -----
with tab_overview:
    st.subheader("Metadata")
    st.markdown(format_metadata_summary(meta))

    with st.expander("Methods & limitations", expanded=False):
        st.markdown(METHODS_SECTION)

    st.subheader("Ranked windows")
    display_cols = ["rank", "start_time", "end_time", "score", "rms", "variance", "kurtosis", "line_length"]
    table_df = scored_df[display_cols].head(60)
    table_df["start_time"] = table_df["start_time"].round(2)
    table_df["end_time"] = table_df["end_time"].round(2)
    table_df["score"] = table_df["score"].round(4)
    for c in ["rms", "variance", "kurtosis", "line_length"]:
        table_df[c] = table_df[c].round(6)
    st.dataframe(table_df, width="stretch", hide_index=True)
    st.caption("Use the sidebar to set **Suspicious** and **Comparison** window by rank.")

    st.subheader("Recording summary")
    n_w = len(scored_df)
    top3 = scored_df.head(3)
    summary_lines = [
        f"- **File:** {meta['filename']}",
        f"- **Duration:** {meta['duration_sec']:.1f} s",
        f"- **Windows:** {n_w}",
        f"- **Top 3 by score:** " + "; ".join(
            [f"Win {int(r['window_idx'])} ({r['start_time']:.1f}–{r['end_time']:.1f} s, score={r['score']:.3f})"
            for _, r in top3.iterrows()
            ]
        ),
    ]
    st.markdown("\n".join(summary_lines))

    st.subheader("Export")
    full_csv = scored_df.to_csv(index=False)
    st.download_button("Download full feature table (CSV)", full_csv, file_name="meg_window_features.csv", mime="text/csv")
    row_sel = scored_df[scored_df["window_idx"] == selected_idx].iloc[0]
    summary_csv = pd.DataFrame([row_sel]).to_csv(index=False)
    st.download_button("Download selected window summary (CSV)", summary_csv, file_name="selected_window_summary.csv", mime="text/csv")

# ----- Compare -----
with tab_compare:
    st.subheader("Suspicious vs comparison window")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Suspicious** (rank " + str(rank_suspicious) + ") — " + f"{start_s:.1f}–{end_s:.1f} s")
        raw_seg_a = raw.copy().crop(tmin=start_s, tmax=end_s)
        data_a = raw_seg_a.get_data()[:max_chs_traces]
        times_a = raw_seg_a.times
        ch_a = raw_seg_a.ch_names[:max_chs_traces]
        fig_a = plot_raw_window(data_a, times_a, ch_a, title="Raw", max_chs=max_chs_traces)
        st.plotly_chart(fig_a, width="stretch", config=_PLOTLY_CONFIG)
        fig_psd_a = plot_psd(raw, start_s, end_s, fmin=1.0, fmax=80.0, title="PSD")
        st.plotly_chart(fig_psd_a, width="stretch", config=_PLOTLY_CONFIG)
        r = scored_df[scored_df["window_idx"] == selected_idx].iloc[0]
        st.markdown(f"Score: **{r['score']:.4f}** · RMS: {r['rms']:.4f} · Var: {r['variance']:.6f} · Kurt: {r['kurtosis']:.4f} · LL: {r['line_length']:.2f}")
    with col_b:
        st.markdown("**Comparison** (rank " + str(rank_comparison) + ") — " + f"{start_c:.1f}–{end_c:.1f} s")
        raw_seg_b = raw.copy().crop(tmin=start_c, tmax=end_c)
        data_b = raw_seg_b.get_data()[:max_chs_traces]
        times_b = raw_seg_b.times
        ch_b = raw_seg_b.ch_names[:max_chs_traces]
        fig_b = plot_raw_window(data_b, times_b, ch_b, title="Raw", max_chs=max_chs_traces)
        st.plotly_chart(fig_b, width="stretch", config=_PLOTLY_CONFIG)
        fig_psd_b = plot_psd(raw, start_c, end_c, fmin=1.0, fmax=80.0, title="PSD")
        st.plotly_chart(fig_psd_b, width="stretch", config=_PLOTLY_CONFIG)
        r = scored_df[scored_df["window_idx"] == comparison_idx].iloc[0]
        st.markdown(f"Score: **{r['score']:.4f}** · RMS: {r['rms']:.4f} · Var: {r['variance']:.6f} · Kurt: {r['kurtosis']:.4f} · LL: {r['line_length']:.2f}")

# ----- Raw -----
with tab_raw:
    st.subheader(f"Raw traces — window {selected_idx} ({start_s:.1f}–{end_s:.1f} s)")
    raw_seg = raw.copy().crop(tmin=start_s, tmax=end_s)
    data_seg = raw_seg.get_data()[:max_chs_traces]
    times_seg = raw_seg.times
    ch_names = raw_seg.ch_names[:max_chs_traces]
    fig = plot_raw_window(data_seg, times_seg, ch_names, title="", max_chs=max_chs_traces)
    st.plotly_chart(fig, width="stretch", config=_PLOTLY_CONFIG)

# ----- Spectral -----
with tab_spectral:
    st.subheader(f"PSD — window {selected_idx} ({start_s:.1f}–{end_s:.1f} s)")
    fig_psd = plot_psd(raw, start_s, end_s, fmin=1.0, fmax=80.0, title="Mean PSD")
    st.plotly_chart(fig_psd, width="stretch", config=_PLOTLY_CONFIG)

# ----- Time–frequency -----
with tab_tf:
    st.subheader(f"Time–frequency — window {selected_idx} ({start_s:.1f}–{end_s:.1f} s)")
    try:
        picks_mag = mne.pick_types(raw.info, meg="mag", exclude=[])
        ch_indices = list(picks_mag[:3]) if len(picks_mag) >= 3 else list(picks_mag[:1])
    except Exception:
        ch_indices = [0]
    fig_tf = plot_spectrogram(raw, start_s, end_s, ch_indices=ch_indices, fmin=2.0, fmax=40.0, title="Spectrogram (mean over first MEG mag channels)")
    st.plotly_chart(fig_tf, width="stretch", config=_PLOTLY_CONFIG)

# ----- Topomap -----
with tab_topomap:
    st.subheader(f"Topographic summary — window {selected_idx} ({start_s:.1f}–{end_s:.1f} s)")
    st.caption(
        "Interactive Plotly map: **hover** sensors for channel name and power, **scroll** to zoom, **drag** to pan, "
        "**double-click** to reset. Colors use **log₁₀** of mean theta-band PSD (T²/Hz) for readable contrast. "
        "Changing **time** only re-crops the window (fast); changing **frame length** re-prepares the segment once."
    )
    band_theta = (4.0, 8.0)
    if meta.get("sensor_locations_present"):
        sfreq_topo = raw.info["sfreq"]
        n_mag_topo = len(mne.pick_types(raw.info, meg="mag", exclude=[]))
        n_grad_topo = len(mne.pick_types(raw.info, meg="grad", exclude=[]))
        frame_sec_topo, t_center_topo = _frame_and_time_slider_psd("topo_psd", start_s, end_s, sfreq_topo)
        st.caption(
            "Theta PSD needs a **longer frame** than the spatial RMS map (Welch frequency resolution). "
            f"Color limits: **5th–95th percentile** of log₁₀(theta PSD) over time samples in this window. "
            f"Frame **{frame_sec_topo * 1000:.0f} ms** · t = **{t_center_topo:.2f} s**."
        )

        def _topomap_one(ch_type: str):
            prep = prepare_spatial_source(raw, start_s, end_s, ch_type, "rms", (1.0, 40.0))
            _prep_key = (
                selected_idx,
                round(start_s, 4),
                round(end_s, 4),
                round(frame_sec_topo, 5),
                "psd_theta",
                ch_type,
            )
            _cache = st.session_state.get("topomap_psd_fast_cache")
            if _cache is None or _cache.get("key") != _prep_key:
                z1, z2 = psd_topomap_value_limits(
                    raw,
                    start_s,
                    end_s,
                    frame_sec_topo,
                    band=band_theta,
                    ch_type=ch_type,
                    prepared=prep,
                )
                st.session_state["topomap_psd_fast_cache"] = {"key": _prep_key, "zlim": (z1, z2)}
            else:
                z1, z2 = _cache["zlim"]
            data_t, pos_t, names_t = compute_topomap_data(
                raw,
                start_s,
                end_s,
                band=band_theta,
                ch_type=ch_type,
                t_center=t_center_topo,
                frame_sec=frame_sec_topo,
                prepared=prep,
                win_start=start_s if prep is not None else None,
            )
            return data_t, pos_t, names_t, z1, z2

        data_topo, pos_topo, names_topo, zmin_t, zmax_t = None, None, None, None, None
        title_topo = ""
        if n_mag_topo > 0:
            data_topo, pos_topo, names_topo, zmin_t, zmax_t = _topomap_one("mag")
            if data_topo is not None and pos_topo is not None and names_topo:
                title_topo = "Theta (4–8 Hz) band power — magnetometers"
        if (data_topo is None or pos_topo is None or not names_topo) and n_grad_topo > 0:
            data_topo, pos_topo, names_topo, zmin_t, zmax_t = _topomap_one("grad")
            if data_topo is not None and pos_topo is not None and names_topo:
                title_topo = "Theta (4–8 Hz) band power — gradiometers"

        if data_topo is not None and pos_topo is not None and names_topo:
            zlim_t = (zmin_t, zmax_t) if zmin_t is not None and zmax_t is not None else None
            fig_topo = plot_topomap_plotly(
                data_topo,
                pos_topo,
                names_topo,
                title=title_topo,
                zlim_plot=zlim_t,
                cbar_title="log₁₀ power<br>(T²/Hz), 4–8 Hz",
            )
            st.plotly_chart(fig_topo, width="stretch", config=_PLOTLY_CONFIG)
        elif n_mag_topo == 0 and n_grad_topo == 0:
            st.info("No MEG magnetometer or gradiometer channels found; topomap skipped.")
        else:
            st.info("Could not build sensor layout for topomap (missing or incompatible channel positions).")
    else:
        st.info("Sensor locations not available for this recording; topomap skipped.")

# ----- 3D sensor helmet (interactive, same band as topomap) -----
with tab_3d:
    st.subheader(f"3D sensor view — window {selected_idx} ({start_s:.1f}–{end_s:.1f} s)")
    st.caption(
        "**Physical MEG sensor positions** from the FIF (meters, head-related coordinates), colored by **theta (4–8 Hz) band power**. "
        "Drag to rotate, scroll to zoom. This is **not** a cortical brain surface (no MRI mesh or source localization). "
        "Changing **time** only re-crops the window (fast); changing **frame length** re-prepares the segment once."
    )
    with st.expander("What this is / isn’t", expanded=False):
        st.markdown(
            """
- **Is:** A 3D scatter plot of coil locations with the same PSD-based power used in the **Topomap** tab.
- **Is not:** Activity painted on the brain; getting that needs forward/inverse models and typically an anatomical MRI.
- **Requires:** Channel positions in the FIF (same as topomap); demo synthetic data has no 3D layout.
            """
        )
    band_3d = (4.0, 8.0)
    if meta.get("sensor_locations_present"):
        sfreq_3d = raw.info["sfreq"]
        n_mag_3d = len(mne.pick_types(raw.info, meg="mag", exclude=[]))
        n_grad_3d = len(mne.pick_types(raw.info, meg="grad", exclude=[]))
        frame_sec_3d, t_center_3d = _frame_and_time_slider_psd("s3d_psd", start_s, end_s, sfreq_3d)
        st.caption(
            "Theta PSD needs a **longer frame** than the spatial RMS map (Welch frequency resolution). "
            f"Color limits: **5th–95th percentile** of log₁₀(theta PSD) over time samples in this window. "
            f"Frame **{frame_sec_3d * 1000:.0f} ms** · t = **{t_center_3d:.2f} s**."
        )

        def _sensor3d_one(ch_type: str):
            prep = prepare_spatial_source(raw, start_s, end_s, ch_type, "rms", (1.0, 40.0))
            _prep_key = (
                selected_idx,
                round(start_s, 4),
                round(end_s, 4),
                round(frame_sec_3d, 5),
                "psd_theta_3d",
                ch_type,
            )
            _cache = st.session_state.get("sensor3d_psd_fast_cache")
            if _cache is None or _cache.get("key") != _prep_key:
                z1, z2 = psd_topomap_value_limits(
                    raw,
                    start_s,
                    end_s,
                    frame_sec_3d,
                    band=band_3d,
                    ch_type=ch_type,
                    prepared=prep,
                )
                st.session_state["sensor3d_psd_fast_cache"] = {"key": _prep_key, "zlim": (z1, z2)}
            else:
                z1, z2 = _cache["zlim"]
            p_t, xyz_t, names_t = compute_sensor_activity_3d(
                raw,
                start_s,
                end_s,
                band=band_3d,
                ch_type=ch_type,
                t_center=t_center_3d,
                frame_sec=frame_sec_3d,
                prepared=prep,
                win_start=start_s if prep is not None else None,
            )
            return p_t, xyz_t, names_t, z1, z2

        p3, xyz3, names3, z3_min, z3_max = None, None, None, None, None
        title_3d = ""
        if n_mag_3d > 0:
            p3, xyz3, names3, z3_min, z3_max = _sensor3d_one("mag")
            if p3 is not None and xyz3 is not None and names3:
                title_3d = "Theta (4–8 Hz) band power — magnetometers (3D)"
        if (p3 is None or xyz3 is None or not names3) and n_grad_3d > 0:
            p3, xyz3, names3, z3_min, z3_max = _sensor3d_one("grad")
            if p3 is not None and xyz3 is not None and names3:
                title_3d = "Theta (4–8 Hz) band power — gradiometers (3D)"

        if p3 is not None and xyz3 is not None and names3:
            zlim_3d = (z3_min, z3_max) if z3_min is not None and z3_max is not None else None
            fig_3d = plot_sensors_3d_plotly(
                p3,
                xyz3,
                names3,
                title=title_3d,
                zlim_plot=zlim_3d,
            )
            st.plotly_chart(fig_3d, width="stretch", config=_PLOTLY_CONFIG)
        elif n_mag_3d == 0 and n_grad_3d == 0:
            st.info("No MEG magnetometer or gradiometer channels found; 3D sensor view skipped.")
        else:
            st.info("Could not build a 3D sensor view (missing layout or 3D positions in the file).")
    else:
        st.info("Sensor locations not available; 3D sensor view skipped.")

# ----- Spatial dynamics (time-scrubbable sensor-space heatmap) -----
with tab_spatial:
    st.subheader(f"Spatial activity over time — window {selected_idx} ({start_s:.1f}–{end_s:.1f} s)")
    st.caption(
        "Interactive Plotly map (hover, zoom, pan). **Sensor-space** field strength from a short time slice; colors use **log₁₀ RMS** for contrast. "
        "Not a cortical source image. Changing **time** only re-crops the window (fast); changing **frame length** or **metric** re-runs filtering once."
    )
    with st.expander("Assumptions & limitations", expanded=False):
        st.markdown(
            """
- **Sensor space:** Values are derived from MEG sensors on the helmet and interpolated to a 2D scalp map. They reflect **measured magnetic field patterns**, not estimated neural current inside the brain.
- **No source localization:** There is no forward/inverse model; do not interpret patches as “activity in” a brain region.
- **Scaling:** The color bar uses **log₁₀(RMS)** with limits from the **5th–95th percentile** of log-values sampled across the **selected window**, so the map has usable contrast while you drag the time slider.
- **Metadata:** Files without sensor positions, or channel names/layouts that do not match a known MEG layout, cannot produce this view.
            """
        )

    win_dur = end_s - start_s
    sfreq = raw.info["sfreq"]
    n_mag = len(mne.pick_types(raw.info, meg="mag", exclude=[]))
    n_grad = len(mne.pick_types(raw.info, meg="grad", exclude=[]))
    if not meta.get("sensor_locations_present"):
        st.info(
            "Sensor locations are not available for this recording (no digitization / channel positions in the file). "
            "Spatial dynamics cannot be shown. Use a full FIF with head geometry and MEG channel layout, or another recording."
        )
    elif n_mag == 0 and n_grad == 0:
        st.info("No MEG magnetometer or gradiometer channels found; spatial map skipped.")
    else:
        default_type = "mag" if n_mag > 0 else "grad"
        type_options = []
        if n_mag > 0:
            type_options.append("mag")
        if n_grad > 0:
            type_options.append("grad")
        ch_type_sp = st.radio(
            "MEG channel type",
            options=type_options,
            index=type_options.index(default_type),
            horizontal=True,
            key="spatial_ch_type",
        )
        metric_label = st.selectbox(
            "Activity in each short frame",
            ["RMS (broadband)", "Band-limited RMS (1–40 Hz)"],
            key="spatial_metric",
        )
        metric_key = "rms" if metric_label.startswith("RMS (broadband)") else "band_rms"
        band_sp = (1.0, 40.0)
        frame_ms_choice = st.select_slider(
            "Frame length (analysis window around the time handle)",
            options=[50, 100, 200, 500],
            value=100,
            key="spatial_frame_ms",
        )
        frame_sec = frame_ms_choice / 1000.0
        min_half = max(2.0 / sfreq, 1e-4)
        if frame_sec >= win_dur:
            frame_sec = max(min_half * 4, win_dur * 0.25)
            st.caption(
                f"The selected analysis window is shorter than the requested frame; using **{frame_sec * 1000:.0f} ms** frames instead."
            )
        frame_sec = min(frame_sec, max(win_dur - 2 * min_half, min_half * 4))

        t_lo = start_s + frame_sec / 2.0
        t_hi = end_s - frame_sec / 2.0
        if t_hi <= t_lo:
            t_center = (start_s + end_s) / 2.0
            st.caption(
                "Window is very short relative to the frame length; the map uses a single centered time (drag has no effect)."
            )
            t_center_val = t_center
        else:
            step = max(0.01, win_dur / 200.0)
            mid = (t_lo + t_hi) / 2.0
            t_center_val = st.slider(
                "Time (s) within the selected window — drag to see spatial pattern evolve",
                min_value=float(t_lo),
                max_value=float(t_hi),
                value=float(mid),
                step=float(step),
                key="spatial_time_slider",
            )

        # One filter over the window + cached zlim; slider only crops short segments (fast).
        _prep_key = (
            selected_idx,
            round(start_s, 4),
            round(end_s, 4),
            round(frame_sec, 5),
            metric_key,
            ch_type_sp,
        )
        _cache = st.session_state.get("spatial_fast_cache")
        if _cache is None or _cache.get("key") != _prep_key:
            _prepared = prepare_spatial_source(
                raw, start_s, end_s, ch_type_sp, metric_key, band_sp
            )
            if _prepared is not None:
                zmin_l, zmax_l = spatial_topomap_value_limits(
                    raw,
                    start_s,
                    end_s,
                    frame_sec,
                    ch_type=ch_type_sp,
                    metric=metric_key,
                    band=band_sp,
                    in_log_space=True,
                    prepared=_prepared,
                )
            else:
                zmin_l, zmax_l = spatial_topomap_value_limits(
                    raw,
                    start_s,
                    end_s,
                    frame_sec,
                    ch_type=ch_type_sp,
                    metric=metric_key,
                    band=band_sp,
                    in_log_space=True,
                )
            st.session_state["spatial_fast_cache"] = {
                "key": _prep_key,
                "prepared": _prepared,
                "zlim": (zmin_l, zmax_l),
            }
        else:
            _prepared = _cache["prepared"]
            zmin_l, zmax_l = _cache["zlim"]

        d_sp, pos_sp, names_sp = compute_spatial_frame_values(
            raw,
            t_center_val,
            frame_sec,
            ch_type=ch_type_sp,
            metric=metric_key,
            band=band_sp,
            prepared=_prepared,
            win_start=start_s if _prepared is not None else None,
        )
        if d_sp is None or pos_sp is None or not names_sp:
            st.warning(
                "Could not build a spatial map for this recording. "
                "Common causes: channel names do not match the expected MEG layout, or positions are missing for the chosen channel type. "
                "Fully processed clinical FIFs with standard Neuromag/Elekta naming usually work."
            )
        else:
            title_sp = (
                f"Field RMS · t = {t_center_val:.2f} s ± {0.5 * frame_sec * 1000:.0f} ms"
            )
            zlim_sp = (
                (zmin_l, zmax_l) if zmin_l is not None and zmax_l is not None else None
            )
            cbar_sp = (
                "log₁₀ RMS<br>(T)"
                if metric_key == "rms"
                else "log₁₀ band RMS<br>(T), 1–40 Hz"
            )
            fig_sp = plot_topomap_plotly(
                d_sp,
                pos_sp,
                names_sp,
                title=title_sp,
                use_log10=True,
                zlim_plot=zlim_sp,
                cbar_title=cbar_sp,
                value_mode="rms",
                grid_res=256,
            )
            st.plotly_chart(fig_sp, width="stretch", config=_PLOTLY_CONFIG)
            st.caption(
                f"Window **{start_s:.2f}–{end_s:.2f} s** · Frame **{frame_sec * 1000:.0f} ms** · "
                f"Color limits: **5th–95th percentile** of log₁₀(RMS) over time samples in this window. Double-click plot to reset zoom."
            )

# ----- Embedding -----
with tab_embed:
    st.subheader("2D embedding (PCA)")
    st.caption("Points colored by suspiciousness. Red = suspicious window, blue = comparison. Set both in the sidebar.")
    fig_emb = plot_embedding(embedding_df, score_col="score", selected_idx=selected_idx, comparison_idx=comparison_idx)
    st.plotly_chart(fig_emb, width="stretch", config=_PLOTLY_CONFIG)
    st.dataframe(
        embedding_df[["window_idx", "rank", "score", "pc1", "pc2"]].head(25).round(4),
        width="stretch",
        hide_index=True,
    )

# ----- Plot export (optional; requires kaleido) -----
with tab_overview:
    st.subheader("Save plots")
    export_plot = st.selectbox("Choose plot to export", ["None", "PSD (selected window)", "Embedding"], key="export_plot")
    if export_plot == "PSD (selected window)":
        fig_exp = plot_psd(raw, start_s, end_s, fmin=1.0, fmax=80.0, title="PSD")
        try:
            buf = io.BytesIO()
            fig_exp.write_image(buf, format="png")
            st.download_button("Download PSD as PNG", buf.getvalue(), file_name="psd_selected.png", mime="image/png")
        except Exception:
            st.caption("Install `kaleido` to export plots as PNG: `pip install kaleido`")
    elif export_plot == "Embedding":
        fig_exp = plot_embedding(embedding_df, selected_idx=selected_idx, comparison_idx=comparison_idx)
        try:
            buf = io.BytesIO()
            fig_exp.write_image(buf, format="png")
            st.download_button("Download embedding as PNG", buf.getvalue(), file_name="embedding.png", mime="image/png")
        except Exception:
            st.caption("Install `kaleido` to export plots as PNG: `pip install kaleido`")
