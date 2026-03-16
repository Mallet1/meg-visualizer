"""Per-window heuristic features for MEG data."""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis


def _rms(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Root-mean-square along axis (default: last)."""
    return np.sqrt(np.mean(x ** 2, axis=axis))


def _line_length(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Sum of absolute differences along time axis, per channel."""
    return np.sum(np.abs(np.diff(x, axis=axis)), axis=axis)


def compute_window_features(data: np.ndarray) -> dict:
    """
    Compute RMS, variance, kurtosis, and line length for one window.
    data: (n_channels, n_times). Features are aggregated as mean across channels.
    """
    rms_per_ch = _rms(data, axis=1)
    var_per_ch = np.var(data, axis=1)
    # kurtosis along time, then mean over channels; fisher=False for excess kurtosis
    # nan_to_num: real MEG can have flat segments -> kurtosis returns NaN
    kurt_per_ch = np.nan_to_num(kurtosis(data, axis=1, fisher=False), nan=0.0, posinf=0.0, neginf=0.0)
    ll_per_ch = _line_length(data, axis=1)

    return {
        "rms": float(np.mean(np.nan_to_num(rms_per_ch, nan=0.0))),
        "variance": float(np.mean(np.nan_to_num(var_per_ch, nan=0.0))),
        "kurtosis": float(np.mean(kurt_per_ch)),
        "line_length": float(np.mean(np.nan_to_num(ll_per_ch, nan=0.0))),
    }


def build_feature_table(
    raw_data: np.ndarray,
    sfreq: float,
    window_specs: list,
) -> pd.DataFrame:
    """
    Build a per-window feature DataFrame.
    raw_data: (n_channels, n_times)
    window_specs: list of (start, end, t_start, t_end) from windowing.sliding_windows
    """
    rows = []
    for idx, (start, end, t_start, t_end) in enumerate(window_specs):
        chunk = raw_data[:, start:end]
        feats = compute_window_features(chunk)
        rows.append({
            "window_idx": idx,
            "start_time": t_start,
            "end_time": t_end,
            **feats,
        })
    return pd.DataFrame(rows)
