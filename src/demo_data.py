"""Generate synthetic MEG-like Raw data for demo mode."""

import numpy as np
import mne
from mne.io import RawArray


def make_demo_raw(
    duration_sec: float = 120.0,
    sfreq: float = 1000.0,
    n_mag: int = 102,
    n_grad: int = 204,
) -> RawArray:
    """
    Create a synthetic MEG Raw object for testing and demo.
    Channel layout mimics typical MEG (mags + grads). No real physiology.
    """
    n_ch = n_mag + n_grad
    n_times = int(duration_sec * sfreq)

    # Simple synthetic signal: low-freq + a bit of noise
    t = np.arange(n_times) / sfreq
    rng = np.random.default_rng(42)
    data = np.zeros((n_ch, n_times))
    for i in range(n_ch):
        # Baseline + random walk + noise
        data[i] = 0.1 * np.sin(2 * np.pi * 2 * t) + np.cumsum(rng.standard_normal(n_times) * 1e-3) + rng.standard_normal(n_times) * 1e-4

    ch_names = [f"MEG{i+1:03d}" for i in range(n_mag)] + [f"MEG{i+1:03d}" for i in range(n_mag, n_ch)]
    ch_types = ["mag"] * n_mag + ["grad"] * n_grad
    info = mne.create_info(ch_names, sfreq, ch_types)
    raw = RawArray(data, info, verbose=False)
    raw.set_meas_date(None)
    return raw
