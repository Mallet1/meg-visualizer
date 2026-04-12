"""Per-frame sensor values for Spatial dynamics (single module — avoids partial sync with plots.py)."""

from typing import Optional

import numpy as np
import mne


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
    Per-sensor scalar activity for a short slice around t_center (sensor-space topomap).

    metric:
      - 'rms': broadband RMS amplitude in the frame
      - 'band_rms': band-pass filter then RMS in the frame (band = fmin, fmax Hz)

    If ``prepared`` is set (from :func:`src.spatial_prep.prepare_spatial_source`), ``win_start``
    must be the recording time at the start of that segment. Filtering is **not** repeated.

    Returns (values_1d, pos_2d, ch_names) or (None, None, None) if layout/data unavailable.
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
