"""
MEG Seizure Explorer — seizure-focused MEG exploratory tool.
Load FIF or demo data, sliding windows, heuristic features, ranking,
comparison workflow, time–frequency, topomap, and export.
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
    plot_topomap_matplotlib,
)
from src.methods import METHODS_SECTION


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
tab_overview, tab_compare, tab_raw, tab_spectral, tab_tf, tab_topomap, tab_embed = st.tabs([
    "Overview",
    "Compare windows",
    "Raw traces",
    "Spectral",
    "Time–frequency",
    "Topomap",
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
        st.plotly_chart(fig_a, width="stretch")
        fig_psd_a = plot_psd(raw, start_s, end_s, fmin=1.0, fmax=80.0, title="PSD")
        st.plotly_chart(fig_psd_a, width="stretch")
        r = scored_df[scored_df["window_idx"] == selected_idx].iloc[0]
        st.markdown(f"Score: **{r['score']:.4f}** · RMS: {r['rms']:.4f} · Var: {r['variance']:.6f} · Kurt: {r['kurtosis']:.4f} · LL: {r['line_length']:.2f}")
    with col_b:
        st.markdown("**Comparison** (rank " + str(rank_comparison) + ") — " + f"{start_c:.1f}–{end_c:.1f} s")
        raw_seg_b = raw.copy().crop(tmin=start_c, tmax=end_c)
        data_b = raw_seg_b.get_data()[:max_chs_traces]
        times_b = raw_seg_b.times
        ch_b = raw_seg_b.ch_names[:max_chs_traces]
        fig_b = plot_raw_window(data_b, times_b, ch_b, title="Raw", max_chs=max_chs_traces)
        st.plotly_chart(fig_b, width="stretch")
        fig_psd_b = plot_psd(raw, start_c, end_c, fmin=1.0, fmax=80.0, title="PSD")
        st.plotly_chart(fig_psd_b, width="stretch")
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
    st.plotly_chart(fig, width="stretch")

# ----- Spectral -----
with tab_spectral:
    st.subheader(f"PSD — window {selected_idx} ({start_s:.1f}–{end_s:.1f} s)")
    fig_psd = plot_psd(raw, start_s, end_s, fmin=1.0, fmax=80.0, title="Mean PSD")
    st.plotly_chart(fig_psd, width="stretch")

# ----- Time–frequency -----
with tab_tf:
    st.subheader(f"Time–frequency — window {selected_idx} ({start_s:.1f}–{end_s:.1f} s)")
    try:
        picks_mag = mne.pick_types(raw.info, meg="mag", exclude=[])
        ch_indices = list(picks_mag[:3]) if len(picks_mag) >= 3 else list(picks_mag[:1])
    except Exception:
        ch_indices = [0]
    fig_tf = plot_spectrogram(raw, start_s, end_s, ch_indices=ch_indices, fmin=2.0, fmax=40.0, title="Spectrogram (mean over first MEG mag channels)")
    st.plotly_chart(fig_tf, width="stretch")

# ----- Topomap -----
with tab_topomap:
    st.subheader(f"Topographic summary — window {selected_idx}")
    if meta.get("sensor_locations_present"):
        data_topo, pos_topo, _ = compute_topomap_data(raw, start_s, end_s, band=(4.0, 8.0), ch_type="mag")
        if data_topo is not None and pos_topo is not None:
            fig_topo = plot_topomap_matplotlib(data_topo, pos_topo, title="Theta (4–8 Hz) band power")
            st.pyplot(fig_topo)
            import matplotlib.pyplot as plt
            plt.close(fig_topo)
        else:
            data_topo, pos_topo, _ = compute_topomap_data(raw, start_s, end_s, band=(4.0, 8.0), ch_type="grad")
            if data_topo is not None and pos_topo is not None:
                fig_topo = plot_topomap_matplotlib(data_topo, pos_topo, title="Theta (4–8 Hz) band power (grad)")
                st.pyplot(fig_topo)
                import matplotlib.pyplot as plt
                plt.close(fig_topo)
            else:
                st.info("Could not build sensor layout for topomap (missing or incompatible channel positions).")
    else:
        st.info("Sensor locations not available for this recording; topomap skipped.")

# ----- Embedding -----
with tab_embed:
    st.subheader("2D embedding (PCA)")
    st.caption("Points colored by suspiciousness. Red = suspicious window, blue = comparison. Set both in the sidebar.")
    fig_emb = plot_embedding(embedding_df, score_col="score", selected_idx=selected_idx, comparison_idx=comparison_idx)
    st.plotly_chart(fig_emb, width="stretch")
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
