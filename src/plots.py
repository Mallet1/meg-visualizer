"""Plotting helpers: raw traces, PSD, embedding, spectrogram, topomap."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import mne

try:
    from scipy.signal import spectrogram
except ImportError:
    spectrogram = None


def plot_raw_window(
    data: np.ndarray,
    times: np.ndarray,
    ch_names: list,
    title: str = "Raw traces",
    max_chs: int = 30,
) -> go.Figure:
    """
    Plot multichannel traces for one window.
    data (n_ch, n_times), times (n_times).
    """
    n_ch = min(data.shape[0], max_chs)
    data = data[:n_ch]
    ch_names = ch_names[:n_ch] if ch_names else [f"Ch{i}" for i in range(n_ch)]

    fig = make_subplots(
        rows=n_ch,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        subplot_titles=ch_names,
    )
    for i in range(n_ch):
        fig.add_trace(
            go.Scatter(x=times, y=data[i], mode="lines", name=ch_names[i]),
            row=i + 1,
            col=1,
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        height=max(400, n_ch * 24),
        showlegend=False,
        margin=dict(l=80, t=48),
    )
    fig.update_xaxes(title_text="Time (s)")
    return fig


def plot_psd(
    raw: "mne.io.Raw",
    start: float,
    end: float,
    fmin: float = 1.0,
    fmax: float = 80.0,
    picks: list = None,
    title: str = "PSD",
) -> go.Figure:
    """Compute PSD for a segment and plot mean over channels."""
    raw_seg = raw.copy().crop(tmin=start, tmax=end)
    if picks is not None:
        raw_seg.pick(picks)
    psd = raw_seg.compute_psd(fmin=fmin, fmax=fmax, verbose=False)
    freqs = psd.freqs
    psd_data = np.mean(psd.get_data(), axis=0)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs,
            y=10 * np.log10(psd_data + 1e-20),
            mode="lines",
            name="Mean PSD",
            line=dict(width=1.5),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Frequency (Hz)",
        yaxis_title="Power (dB)",
        height=360,
        margin=dict(t=48),
    )
    return fig


def plot_embedding(
    df: pd.DataFrame,
    score_col: str = "score",
    x_col: str = "pc1",
    y_col: str = "pc2",
    selected_idx: int = None,
    comparison_idx: int = None,
    title: str = "Window embedding (PCA)",
) -> go.Figure:
    """Scatter plot of windows in 2D; color by score. Highlight selected and optional comparison."""
    fig = go.Figure()
    if score_col not in df.columns:
        df = df.copy()
        df[score_col] = 0.0
    scatter = go.Scatter(
        x=df[x_col],
        y=df[y_col],
        mode="markers",
        marker=dict(
            size=8,
            color=df[score_col],
            colorscale="Viridis",
            colorbar=dict(title="Score"),
            line=dict(width=0.5, color="gray"),
        ),
        text=[f"Win {i}" for i in df.get("window_idx", range(len(df)))],
        customdata=df.get("window_idx", np.arange(len(df))),
        hovertemplate="Window %{customdata}<br>PC1: %{x:.3f}<br>PC2: %{y:.3f}<extra></extra>",
        name="windows",
    )
    fig.add_trace(scatter)
    if selected_idx is not None and selected_idx in df.get("window_idx", []).values:
        row = df.loc[df["window_idx"] == selected_idx].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[row[x_col]],
                y=[row[y_col]],
                mode="markers",
                marker=dict(size=14, symbol="circle-open", line=dict(width=3, color="red")),
                name="Suspicious",
            )
        )
    if comparison_idx is not None and comparison_idx in df.get("window_idx", []).values:
        row = df.loc[df["window_idx"] == comparison_idx].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[row[x_col]],
                y=[row[y_col]],
                mode="markers",
                marker=dict(size=14, symbol="circle-open", line=dict(width=3, color="blue")),
                name="Comparison",
            )
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="PC1",
        yaxis_title="PC2",
        height=480,
        showlegend=True,
        margin=dict(t=48),
    )
    return fig


def plot_spectrogram(
    raw: "mne.io.Raw",
    start: float,
    end: float,
    ch_indices: list = None,
    fmin: float = 2.0,
    fmax: float = 40.0,
    nperseg: int = 256,
    title: str = "Spectrogram",
) -> go.Figure:
    """
    Time–frequency spectrogram for selected window.
    ch_indices: list of channel indices to average (default: first MEG mag or first channel).
    """
    if spectrogram is None:
        fig = go.Figure()
        fig.add_annotation(text="scipy.signal.spectrogram required", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    raw_seg = raw.copy().crop(tmin=start, tmax=end)
    data, times = raw_seg.get_data(return_times=True)
    sfreq = raw_seg.info["sfreq"]
    if ch_indices is not None:
        data = data[ch_indices]
    if data.size == 0:
        data = raw_seg.get_data()
    # average over chosen channels
    sig = np.mean(data, axis=0)
    f, t, Sxx = spectrogram(sig, fs=sfreq, nperseg=min(nperseg, len(sig) // 4 or 1))
    mask = (f >= fmin) & (f <= fmax)
    f, Sxx = f[mask], Sxx[mask, :]
    Sxx_db = 10 * np.log10(Sxx + 1e-20)
    fig = go.Figure(
        data=go.Heatmap(
            x=times,
            y=f,
            z=Sxx_db,
            colorscale="Viridis",
            colorbar=dict(title="Power (dB)"),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        height=400,
        margin=dict(t=48),
    )
    return fig


def compute_topomap_data(
    raw: "mne.io.Raw",
    start: float,
    end: float,
    band: tuple = (4.0, 8.0),
    ch_type: str = "mag",
) -> tuple:
    """
    Compute band power per channel for topomap.
    Returns (data_1d, pos_2d, ch_names) or (None, None, None) if layout unavailable.
    """
    try:
        layout = mne.find_layout(raw.info, ch_type=ch_type)
        if layout is None:
            return None, None, None
    except Exception:
        return None, None, None
    picks = mne.pick_types(raw.info, meg=ch_type, exclude=[])
    if len(picks) == 0:
        return None, None, None
    raw_seg = raw.copy().crop(tmin=start, tmax=end)
    raw_seg.pick(picks)
    psd = raw_seg.compute_psd(fmin=band[0], fmax=band[1], verbose=False)
    freqs = psd.freqs
    power = np.mean(psd.get_data(), axis=1)  # (n_ch,)
    ch_names = raw_seg.ch_names
    pos = []
    data = []
    for i, ch in enumerate(ch_names):
        if ch in layout.names:
            idx = layout.names.index(ch)
            pos.append(layout.pos[idx])
            data.append(power[i])
    if len(data) == 0:
        return None, None, None
    return np.array(data), np.array(pos), ch_names


def plot_topomap_matplotlib(data_1d: np.ndarray, pos_2d: np.ndarray, title: str = "Band power"):
    """
    Plot topomap using MNE (matplotlib). Returns matplotlib Figure.
    Caller can use st.pyplot(fig).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mne.viz import plot_topomap
    fig, ax = plt.subplots(figsize=(4, 3.5))
    plot_topomap(data_1d, pos_2d, names=None, show=False, axes=ax, contours=0)
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    return fig
