"""Plotting helpers: raw traces, PSD, embedding, spectrogram, topomap, 3D sensors, spatial frames."""

from typing import Optional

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


def _segment_raw_for_time_frame(
    raw: "mne.io.Raw",
    picks: np.ndarray,
    t_center: float,
    frame_sec: float,
    prepared: Optional["mne.io.Raw"] = None,
    win_start: Optional[float] = None,
) -> Optional["mne.io.Raw"]:
    """Crop to a short slice around ``t_center`` (recording seconds). Used for PSD topomap/3D."""
    if frame_sec <= 0:
        return None
    half = frame_sec / 2.0
    if prepared is not None and win_start is not None:
        t_rel = t_center - win_start
        t0 = max(0.0, t_rel - half)
        t1 = min(float(prepared.times[-1]), t_rel + half)
        if t1 - t0 < 1.0 / prepared.info["sfreq"]:
            return None
        seg = prepared.copy().crop(tmin=t0, tmax=t1)
        seg.load_data()
        return seg
    t0 = max(float(raw.times[0]), t_center - half)
    t1 = min(float(raw.times[-1]), t_center + half)
    if t1 - t0 < 1.0 / raw.info["sfreq"]:
        return None
    raw_seg = raw.copy().crop(tmin=t0, tmax=t1)
    raw_seg.pick(picks)
    raw_seg.load_data()
    return raw_seg


def compute_topomap_data(
    raw: "mne.io.Raw",
    start: float,
    end: float,
    band: tuple = (4.0, 8.0),
    ch_type: str = "mag",
    *,
    t_center: Optional[float] = None,
    frame_sec: Optional[float] = None,
    prepared: Optional["mne.io.Raw"] = None,
    win_start: Optional[float] = None,
) -> tuple:
    """
    Compute band power per channel for topomap.
    Returns (data_1d, pos_2d, ch_names) or (None, None, None) if layout unavailable.

    If ``t_center`` and ``frame_sec`` are set, PSD is computed on that short slice only
    (optionally from ``prepared`` = window cropped once + picks, with ``win_start``).
    Otherwise PSD uses the full interval [start, end] (original behavior).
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

    if t_center is not None and frame_sec is not None:
        raw_seg = _segment_raw_for_time_frame(
            raw, picks, float(t_center), float(frame_sec), prepared, win_start
        )
        if raw_seg is None:
            return None, None, None
    else:
        raw_seg = raw.copy().crop(tmin=start, tmax=end)
        raw_seg.pick(picks)

    psd = raw_seg.compute_psd(fmin=band[0], fmax=band[1], verbose=False)
    power = np.mean(psd.get_data(), axis=1)  # (n_ch,)
    ch_names = raw_seg.ch_names
    pos = []
    data = []
    names_plotted = []
    for i, ch in enumerate(ch_names):
        if ch in layout.names:
            idx = layout.names.index(ch)
            pos.append(layout.pos[idx])
            data.append(power[i])
            names_plotted.append(ch)
    if len(data) == 0:
        return None, None, None
    return np.array(data), np.array(pos), names_plotted


def compute_sensor_activity_3d(
    raw: "mne.io.Raw",
    start: float,
    end: float,
    band: tuple = (4.0, 8.0),
    ch_type: str = "mag",
    *,
    t_center: Optional[float] = None,
    frame_sec: Optional[float] = None,
    prepared: Optional["mne.io.Raw"] = None,
    win_start: Optional[float] = None,
) -> tuple:
    """
    Band-limited PSD per sensor (same as 2D topomap) with 3D positions from the FIF.

    Positions are coil locations in **meters** in the head-related coordinate frame
    stored in the file (typical Neuromag/Elekta FIF). This is a **sensor helmet**, not
    a cortical mesh.

    Optional ``t_center`` / ``frame_sec`` / ``prepared`` / ``win_start``: same semantics
    as :func:`compute_topomap_data`.

    Returns (power_1d, pos_xyz (n, 3), names) or (None, None, None).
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

    if t_center is not None and frame_sec is not None:
        raw_seg = _segment_raw_for_time_frame(
            raw, picks, float(t_center), float(frame_sec), prepared, win_start
        )
        if raw_seg is None:
            return None, None, None
    else:
        raw_seg = raw.copy().crop(tmin=start, tmax=end)
        raw_seg.pick(picks)

    psd = raw_seg.compute_psd(fmin=band[0], fmax=band[1], verbose=False)
    power = np.mean(psd.get_data(), axis=1)
    ch_names = raw_seg.ch_names
    pts = []
    vals = []
    names_out = []
    for i, ch in enumerate(ch_names):
        if ch not in layout.names:
            continue
        try:
            idx_full = raw.ch_names.index(ch)
        except ValueError:
            continue
        loc = raw.info["chs"][idx_full]["loc"]
        if loc is None or not np.all(np.isfinite(loc[:3])):
            continue
        pts.append(loc[:3])
        vals.append(power[i])
        names_out.append(ch)
    if len(vals) == 0:
        return None, None, None
    return np.array(vals, dtype=np.float64), np.array(pts, dtype=np.float64), names_out


def psd_topomap_value_limits(
    raw: "mne.io.Raw",
    win_start: float,
    win_end: float,
    frame_sec: float,
    band: tuple = (4.0, 8.0),
    ch_type: str = "mag",
    n_samples: int = 12,
    prepared: Optional["mne.io.Raw"] = None,
) -> tuple:
    """Log₁₀ color limits (5th–95th percentile) from PSD samples across the window."""
    margin = frame_sec / 2.0 + 1.0 / raw.info["sfreq"]
    lo = win_start + margin
    hi = win_end - margin
    if hi <= lo:
        centers = np.array([(win_start + win_end) / 2.0])
    else:
        centers = np.linspace(lo, hi, min(n_samples, max(3, int((hi - lo) * raw.info["sfreq"] / 50))))

    collected = []
    for tc in centers:
        d, _, _ = compute_topomap_data(
            raw,
            win_start,
            win_end,
            band=band,
            ch_type=ch_type,
            t_center=float(tc),
            frame_sec=frame_sec,
            prepared=prepared,
            win_start=win_start if prepared is not None else None,
        )
        if d is not None and d.size:
            collected.append(np.log10(np.maximum(d.astype(np.float64), 1e-30)))
    if not collected:
        return None, None
    flat = np.concatenate(collected)
    vmin = float(np.percentile(flat, 5))
    vmax = float(np.percentile(flat, 95))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.min(flat)), float(np.max(flat))
        if vmax <= vmin:
            vmax = vmin + 1e-6
    return vmin, vmax


def plot_sensors_3d_plotly(
    power: np.ndarray,
    pos_xyz: np.ndarray,
    ch_names: list,
    title: str = "MEG sensors (3D)",
    *,
    use_log10: bool = True,
    zlim_plot: tuple = None,
) -> go.Figure:
    """Interactive 3D scatter: sensor positions colored by band power.

    ``zlim_plot``: optional (zmin, zmax) in the same units as plotted colors (log₁₀ if use_log10).
    """
    raw_vals = np.asarray(power, dtype=np.float64)
    pos = np.asarray(pos_xyz, dtype=np.float64)
    if pos.shape[0] != len(raw_vals) or pos.shape[1] != 3:
        raise ValueError("pos_xyz must be (n, 3) matching power length")

    if use_log10:
        plot_vals = np.log10(np.maximum(raw_vals, 1e-30))
        cbar_title = "log₁₀ power<br>(T²/Hz)"
    else:
        plot_vals = raw_vals
        cbar_title = "Power (T²/Hz)"

    if zlim_plot is not None and len(zlim_plot) == 2:
        zmin, zmax = float(zlim_plot[0]), float(zlim_plot[1])
        if not np.isfinite(zmin) or not np.isfinite(zmax) or zmax <= zmin:
            zlim_plot = None
    if zlim_plot is None:
        zmin = float(np.percentile(plot_vals, 5))
        zmax = float(np.percentile(plot_vals, 95))
        if zmax <= zmin:
            zmin, zmax = float(plot_vals.min()), float(plot_vals.max())
            if zmax <= zmin:
                zmax = zmin + 1e-6

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=pos[:, 0],
                y=pos[:, 1],
                z=pos[:, 2],
                mode="markers",
                marker=dict(
                    size=7,
                    color=plot_vals,
                    colorscale="Viridis",
                    cmin=zmin,
                    cmax=zmax,
                    colorbar=dict(title=dict(text=cbar_title), len=0.7, y=0.5),
                    line=dict(width=1, color="rgba(255,255,255,0.85)"),
                ),
                text=list(ch_names),
                customdata=np.column_stack([raw_vals, plot_vals]),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "power: %{customdata[0]:.3e} T²/Hz<br>"
                    + ("log₁₀: %{customdata[1]:.3f}<br>" if use_log10 else "")
                    + "<extra></extra>"
                ),
                name="sensors",
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14), y=0.97, x=0.5, xanchor="center"),
        scene=dict(
            xaxis=dict(title="x (m)", backgroundcolor="rgb(248,248,248)", gridcolor="lightgray"),
            yaxis=dict(title="y (m)", backgroundcolor="rgb(248,248,248)", gridcolor="lightgray"),
            zaxis=dict(title="z (m)", backgroundcolor="rgb(248,248,248)", gridcolor="lightgray"),
            aspectmode="data",
            camera=dict(eye=dict(x=1.45, y=1.45, z=1.1)),
        ),
        height=640,
        margin=dict(l=0, r=0, t=72, b=0),
        paper_bgcolor="white",
    )
    return fig


def plot_topomap_plotly(
    data_1d: np.ndarray,
    pos_2d: np.ndarray,
    ch_names: list,
    title: str = "Band power",
    *,
    use_log10: bool = True,
    grid_res: int = 256,
    zlim_plot: tuple = None,
    cbar_title: str = None,
    value_mode: str = "psd",
) -> go.Figure:
    """
    Interactive sensor-space topomap: smooth interpolated surface + sensor markers with hover.

    value_mode:
      - ``psd``: band power density (T²/Hz) hover labels
      - ``rms``: RMS field amplitude (T) hover labels

    zlim_plot: optional (zmin, zmax) in the same units as the plotted colors (log₁₀ domain if use_log10).
    If None, limits use the 5th–95th percentile of the current frame's plotted values.
    """
    from scipy.interpolate import griddata

    pos = np.asarray(pos_2d, dtype=np.float64)
    if pos.ndim == 2 and pos.shape[1] > 2:
        pos = pos[:, :2]
    raw_vals = np.asarray(data_1d, dtype=np.float64)
    if use_log10:
        plot_vals = np.log10(np.maximum(raw_vals, 1e-30))
        if cbar_title is None:
            cbar_title = (
                "log₁₀ RMS<br>(T)" if value_mode == "rms" else "log₁₀ power<br>(T²/Hz)"
            )
    else:
        plot_vals = raw_vals
        if cbar_title is None:
            cbar_title = "RMS (T)" if value_mode == "rms" else "Mean power<br>(T²/Hz)"

    span = max(float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 1])), 1e-6)
    pad = 0.12 * span
    x_min, x_max = pos[:, 0].min() - pad, pos[:, 0].max() + pad
    y_min, y_max = pos[:, 1].min() - pad, pos[:, 1].max() + pad
    xi = np.linspace(x_min, x_max, grid_res)
    yi = np.linspace(y_min, y_max, grid_res)
    Xi, Yi = np.meshgrid(xi, yi)

    Zi = griddata((pos[:, 0], pos[:, 1]), plot_vals, (Xi, Yi), method="cubic", fill_value=np.nan)
    if np.sum(np.isfinite(Zi)) < 0.3 * Zi.size:
        Zi = griddata((pos[:, 0], pos[:, 1]), plot_vals, (Xi, Yi), method="linear", fill_value=np.nan)

    cx, cy = np.mean(pos[:, 0]), np.mean(pos[:, 1])
    R = float(np.max(np.hypot(pos[:, 0] - cx, pos[:, 1] - cy)) * 1.08)
    if R < 1e-9:
        R = 1.0
    mask_out = (Xi - cx) ** 2 + (Yi - cy) ** 2 > R**2
    Zi = np.where(mask_out, np.nan, Zi)

    if zlim_plot is not None and len(zlim_plot) == 2:
        zmin, zmax = float(zlim_plot[0]), float(zlim_plot[1])
        if not np.isfinite(zmin) or not np.isfinite(zmax) or zmax <= zmin:
            zlim_plot = None
    if zlim_plot is None:
        zmin = float(np.nanpercentile(plot_vals, 5))
        zmax = float(np.nanpercentile(plot_vals, 95))
        if not np.isfinite(zmin) or not np.isfinite(zmax) or zmax <= zmin:
            zmin, zmax = float(np.nanmin(plot_vals)), float(np.nanmax(plot_vals))
            if zmax <= zmin:
                zmax = zmin + 1e-6

    if value_mode == "rms":
        hover_linear = "RMS: %{customdata[0]:.3e} T"
    else:
        hover_linear = "Linear power: %{customdata[0]:.3e} T²/Hz"
    hover_log = "log₁₀: %{customdata[1]:.3f}<br>" if use_log10 else ""

    fig = go.Figure()

    fig.add_trace(
        go.Contour(
            x=xi,
            y=yi,
            z=Zi,
            colorscale="Viridis",
            zmin=zmin,
            zmax=zmax,
            contours=dict(showlines=False, coloring="fill"),
            colorbar=dict(
                title=dict(text=cbar_title, side="right"),
                thickness=18,
                len=0.75,
                y=0.5,
                yanchor="middle",
            ),
            hovertemplate="x: %{x:.3f}<br>y: %{y:.3f}<br>z: %{z:.3f}<extra></extra>",
            name="interpolated",
        )
    )

    theta_h = np.linspace(0, 2 * np.pi, 160)
    fig.add_trace(
        go.Scatter(
            x=cx + R * np.cos(theta_h),
            y=cy + R * np.sin(theta_h),
            mode="lines",
            line=dict(color="rgba(30,30,30,0.95)", width=2.5),
            hoverinfo="skip",
            showlegend=False,
            name="head_outline",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=pos[:, 0],
            y=pos[:, 1],
            mode="markers",
            marker=dict(
                size=10,
                color=plot_vals,
                colorscale="Viridis",
                cmin=zmin,
                cmax=zmax,
                line=dict(width=1.5, color="white"),
                symbol="circle",
            ),
            text=list(ch_names),
            customdata=np.column_stack([raw_vals, plot_vals]),
            hovertemplate=(
                "<b>%{text}</b><br>" + hover_linear + "<br>" + hover_log + "<extra></extra>"
            ),
            name="sensors",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14), y=0.98, x=0.5, xanchor="center", yanchor="top"),
        xaxis=dict(
            scaleanchor="y",
            scaleratio=1,
            constrain="domain",
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            title="",
            range=[x_min - 0.02 * (x_max - x_min), x_max + 0.02 * (x_max - x_min)],
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            title="",
            range=[y_min - 0.02 * (y_max - y_min), y_max + 0.02 * (y_max - y_min)],
        ),
        height=580,
        width=600,
        margin=dict(l=52, r=88, t=92, b=52),
        dragmode="zoom",
        hovermode="closest",
        showlegend=False,
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig


def plot_topomap_matplotlib(
    data_1d: np.ndarray,
    pos_2d: np.ndarray,
    title: str = "Band power",
    *,
    ch_type: str = "mag",
    vlim: tuple = None,
    cmap: str = "viridis",
    contours: int = 6,
    colorbar: bool = True,
    cbar_label: str = "",
):
    """
    Plot topomap using MNE (matplotlib). Returns matplotlib Figure.
    Caller can use st.pyplot(fig).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mne.viz import plot_topomap

    pos_plot = np.asarray(pos_2d, dtype=np.float64)
    if pos_plot.ndim == 2 and pos_plot.shape[1] > 2:
        pos_plot = pos_plot[:, :2]

    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    vlim_arg = vlim if vlim is not None else (None, None)
    out = plot_topomap(
        data_1d,
        pos_plot,
        ch_type=ch_type,
        names=None,
        show=False,
        sensors=True,
        axes=ax,
        contours=contours,
        cmap=cmap,
        vlim=vlim_arg,
    )
    im = out[0] if isinstance(out, tuple) else out
    ax.set_title(title, fontsize=12, pad=10)
    if colorbar and im is not None:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.08)
        if cbar_label:
            cbar.set_label(cbar_label, fontsize=10)
    plt.tight_layout()
    return fig


# ----- Spatial dynamics (fast slider: filter window once, crop per time step) -----


def prepare_spatial_source(
    raw: "mne.io.Raw",
    win_start: float,
    win_end: float,
    ch_type: str,
    metric: str,
    band: tuple = (1.0, 40.0),
) -> Optional["mne.io.Raw"]:
    """
    Crop to the analysis window, pick channels, and (for band_rms) band-pass **once**.
    The time slider then only crops short segments (no repeated FIR per frame).
    """
    try:
        layout = mne.find_layout(raw.info, ch_type=ch_type)
        if layout is None:
            return None
    except Exception:
        return None
    picks = mne.pick_types(raw.info, meg=ch_type, exclude=[])
    if len(picks) == 0:
        return None
    seg = raw.copy().crop(tmin=win_start, tmax=win_end)
    seg.pick(picks)
    seg.load_data()
    if metric == "band_rms":
        seg.filter(
            l_freq=band[0],
            h_freq=min(band[1], seg.info["sfreq"] / 2.0 - 1.0),
            fir_design="firwin",
            verbose=False,
        )
    return seg


def compute_spatial_frame_values(
    raw: "mne.io.Raw",
    t_center: float,
    frame_sec: float,
    ch_type: str = "mag",
    metric: str = "rms",
    band: tuple = (1.0, 40.0),
    prepared: Optional["mne.io.Raw"] = None,
    win_start: Optional[float] = None,
) -> tuple:
    """
    Per-sensor RMS for a short slice. If ``prepared`` is set, ``win_start`` is the
    recording time at the start of that segment; filtering is not repeated.
    """
    if frame_sec <= 0:
        return None, None, None
    half = frame_sec / 2.0

    if prepared is not None and win_start is not None:
        t_rel = t_center - win_start
        t0 = max(0.0, t_rel - half)
        t1 = min(float(prepared.times[-1]), t_rel + half)
        if t1 - t0 < 1.0 / prepared.info["sfreq"]:
            return None, None, None
        try:
            layout = mne.find_layout(prepared.info, ch_type=ch_type)
            if layout is None:
                return None, None, None
        except Exception:
            return None, None, None
        raw_seg = prepared.copy().crop(tmin=t0, tmax=t1)
        raw_seg.load_data()
        data = raw_seg.get_data()
        if data.shape[1] < 2:
            return None, None, None
    else:
        t0 = max(float(raw.times[0]), t_center - half)
        t1 = min(float(raw.times[-1]), t_center + half)
        if t1 - t0 < 1.0 / raw.info["sfreq"]:
            return None, None, None

        try:
            layout = mne.find_layout(raw.info, ch_type=ch_type)
            if layout is None:
                return None, None, None
        except Exception:
            return None, None, None

        picks = mne.pick_types(raw.info, meg=ch_type, exclude=[])
        if len(picks) == 0:
            return None, None, None

        raw_seg = raw.copy().crop(tmin=t0, tmax=t1)
        raw_seg.pick(picks)
        raw_seg.load_data()
        data = raw_seg.get_data()
        if data.shape[1] < 2:
            return None, None, None

        if metric == "band_rms":
            raw_seg.filter(
                l_freq=band[0],
                h_freq=min(band[1], raw_seg.info["sfreq"] / 2.0 - 1.0),
                fir_design="firwin",
                verbose=False,
            )
            data = raw_seg.get_data()

    vals = np.sqrt(np.mean(np.asarray(data, dtype=np.float64) ** 2, axis=1))
    ch_names = raw_seg.ch_names
    pos_list = []
    val_list = []
    names_plotted = []
    for i, ch in enumerate(ch_names):
        if ch in layout.names:
            idx = layout.names.index(ch)
            pos_list.append(layout.pos[idx])
            val_list.append(vals[i])
            names_plotted.append(ch)
    if len(val_list) == 0:
        return None, None, None
    return np.array(val_list, dtype=np.float64), np.array(pos_list), names_plotted


def spatial_topomap_value_limits(
    raw: "mne.io.Raw",
    win_start: float,
    win_end: float,
    frame_sec: float,
    ch_type: str = "mag",
    metric: str = "rms",
    band: tuple = (1.0, 40.0),
    n_samples: int = 12,
    in_log_space: bool = False,
    prepared: Optional["mne.io.Raw"] = None,
) -> tuple:
    """Percentile color limits over several time samples in the window (for stable z-scale)."""
    margin = frame_sec / 2.0 + 1.0 / raw.info["sfreq"]
    lo = win_start + margin
    hi = win_end - margin
    if hi <= lo:
        centers = np.array([(win_start + win_end) / 2.0])
    else:
        centers = np.linspace(lo, hi, min(n_samples, max(3, int((hi - lo) * raw.info["sfreq"] / 50))))

    collected = []
    for tc in centers:
        d, _, _ = compute_spatial_frame_values(
            raw,
            float(tc),
            frame_sec,
            ch_type=ch_type,
            metric=metric,
            band=band,
            prepared=prepared,
            win_start=win_start if prepared is not None else None,
        )
        if d is not None and d.size:
            collected.append(d)
    if not collected:
        return None, None
    flat = np.concatenate(collected)
    if in_log_space:
        flat = np.log10(np.maximum(flat.astype(np.float64), 1e-30))
    vmin = float(np.percentile(flat, 5))
    vmax = float(np.percentile(flat, 95))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.min(flat)), float(np.max(flat))
        if vmax <= vmin:
            vmax = vmin + 1e-6
    return vmin, vmax
