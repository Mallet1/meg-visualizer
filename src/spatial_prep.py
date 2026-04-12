"""One-shot window preparation for the Spatial dynamics tab (fast slider path)."""

from typing import Optional

import mne


def prepare_spatial_source(
    raw: "mne.io.Raw",
    win_start: float,
    win_end: float,
    ch_type: str,
    metric: str,
    band: tuple = (1.0, 40.0),
) -> Optional["mne.io.Raw"]:
    """
    Crop to the analysis window, pick channels, and (for band_rms) apply **one** band-pass
    filter to the whole segment. Used so sliding time only crops small pieces — avoids
    re-filtering on every frame (major speedup).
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
