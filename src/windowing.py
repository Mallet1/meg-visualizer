"""Sliding-window segmentation of continuous MEG data."""

from typing import List, Tuple

import numpy as np


def sliding_windows(
    n_times: int,
    sfreq: float,
    window_sec: float,
    step_sec: float,
) -> List[Tuple[int, int, float, float]]:
    """
    Compute window indices (start_sample, end_sample, start_time, end_time).
    Windows are deterministic and non-overlapping in step; overlap = window_sec - step_sec.
    """
    window_samples = int(round(window_sec * sfreq))
    step_samples = int(round(step_sec * sfreq))
    if step_samples < 1:
        step_samples = 1
    if window_samples < step_samples:
        window_samples = step_samples

    windows = []
    start = 0
    while start + window_samples <= n_times:
        end = start + window_samples
        t_start = start / sfreq
        t_end = end / sfreq
        windows.append((start, end, t_start, t_end))
        start += step_samples

    return windows
