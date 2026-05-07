"""
MEG Seizure Explorer — seizure-focused MEG exploratory tool.
Load FIF or demo data, sliding windows, heuristic features, ranking,
comparison workflow, time–frequency, topomap, and 3D sensors.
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
from src.metadata import get_metadata
from src.plots import (
    plot_raw_window,
    plot_psd,
    plot_spectrogram,
    compute_topomap_data,
    compute_sensor_activity_3d,
    plot_topomap_plotly,
    plot_sensors_3d_plotly,
    prepare_spatial_source,
    psd_topomap_value_limits,
)
# Passed explicitly so Streamlit does not route Plotly options through deprecated **kwargs.
_PLOTLY_CONFIG = {"displayModeBar": True, "scrollZoom": True, "responsive": True}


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
    path = st.session_state.get("file_path", "").strip()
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
        return [], pd.DataFrame(), pd.DataFrame()
    feature_df = build_feature_table(data, sfreq, windows)
    scored_df = add_suspiciousness_score(feature_df)
    return windows, feature_df, scored_df


# ----- Page config -----
st.set_page_config(page_title="MEG Seizure Explorer", layout="wide", initial_sidebar_state="expanded")

# ----- Sidebar -----
st.sidebar.title("MEG Seizure Explorer")
st.sidebar.caption("Seizure-focused exploratory MEG visualization")
st.sidebar.markdown("Enter a **path to a FIF file** or use **Demo mode** (no file required).")

demo_mode = st.sidebar.checkbox("Demo mode (synthetic data)", value=True, key="demo_mode")
if demo_mode:
    st.sidebar.number_input("Demo duration (s)", min_value=30.0, max_value=600.0, value=120.0, step=10.0, key="demo_duration_sec")
else:
    st.sidebar.text_input("Path to FIF file", key="file_path", placeholder="/path/to/file_raw_tsss.fif")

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
    st.info("Enter a path to a FIF file in the sidebar, or enable Demo mode.")
    st.stop()
if raw is None:
    st.stop()

# ----- Pipeline -----
windows, feature_df, scored_df = _run_pipeline(raw, window_sec, step_sec)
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
tab_overview, tab_compare, tab_tf, tab_topomap, tab_3d = st.tabs([
    "Overview",
    "Compare windows",
    "Time–frequency",
    "Topomap",
    "3D sensors",
])

# ----- Overview -----
with tab_overview:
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

    st.subheader("Export")
    full_csv = scored_df.to_csv(index=False)
    st.download_button("Download full feature table (CSV)", full_csv, file_name="meg_window_features.csv", mime="text/csv")

    st.subheader("Save plots")
    export_plot = st.selectbox("Choose plot to export", ["None", "PSD (selected window)"], key="export_plot")
    if export_plot == "PSD (selected window)":
        fig_exp = plot_psd(raw, start_s, end_s, fmin=1.0, fmax=80.0, title="PSD")
        try:
            buf = io.BytesIO()
            fig_exp.write_image(buf, format="png")
            st.download_button("Download PSD as PNG", buf.getvalue(), file_name="psd_selected.png", mime="image/png")
        except Exception:
            st.caption("Install `kaleido` to export plots as PNG: `pip install kaleido`")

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
    band_theta = (4.0, 8.0)
    if meta.get("sensor_locations_present"):
        sfreq_topo = raw.info["sfreq"]
        n_mag_topo = len(mne.pick_types(raw.info, meg="mag", exclude=[]))
        n_grad_topo = len(mne.pick_types(raw.info, meg="grad", exclude=[]))
        frame_sec_topo, t_center_topo = _frame_and_time_slider_psd("topo_psd", start_s, end_s, sfreq_topo)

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
    band_3d = (4.0, 8.0)
    if meta.get("sensor_locations_present"):
        sfreq_3d = raw.info["sfreq"]
        n_mag_3d = len(mne.pick_types(raw.info, meg="mag", exclude=[]))
        n_grad_3d = len(mne.pick_types(raw.info, meg="grad", exclude=[]))
        frame_sec_3d, t_center_3d = _frame_and_time_slider_psd("s3d_psd", start_s, end_s, sfreq_3d)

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

