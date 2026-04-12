"""Color-limit scan for Spatial dynamics (kept separate from plots.py to avoid sync issues)."""

from typing import Optional

import numpy as np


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
    """
    Robust color limits across the selected window (samples many time frames).

    If in_log_space is False: returns (vmin, vmax) in **linear** RMS (or band RMS) units.
    If in_log_space is True: returns (zmin, zmax) in **log₁₀(linear)** units for Plotly maps.
    Returns (None, None) if no valid frames.
    """
    from src.spatial_frames import compute_spatial_frame_values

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
