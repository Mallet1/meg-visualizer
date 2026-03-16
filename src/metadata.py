"""Extract and format MEG Raw metadata for display."""

from typing import Any, Optional

import mne
import numpy as np


def get_metadata(raw: "mne.io.Raw", filename: Optional[str] = None) -> dict[str, Any]:
    """
    Return a dict with file name, sfreq, duration, n_channels, channel type counts,
    whether sensor locations are present, and whether annotations are present.
    """
    info = raw.info
    ch_counts = {}
    for ch_type in info.get("chs", []):
        kind = ch_type.get("kind", None)
        # MNE: kind 2 = MEG mag, 3 = MEG grad; we use ch_type from get_channel_types
        pass
    ch_types = raw.get_channel_types()
    for t in ch_types:
        ch_counts[t] = ch_counts.get(t, 0) + 1

    has_locs = False
    for ch in info.get("chs", []):
        if ch.get("loc") is not None and np.any(np.isfinite(ch["loc"])):
            has_locs = True
            break

    # dig or dev_head_t also indicate sensor/head geometry
    if info.get("dig") is not None and len(info["dig"]) > 0:
        has_locs = True
    if info.get("dev_head_t") is not None:
        has_locs = True

    duration = raw.times[-1] - raw.times[0] if len(raw.times) > 0 else 0.0
    n_annot = len(raw.annotations) if raw.annotations is not None else 0
    has_annot = n_annot > 0

    return {
        "filename": filename or "(in-memory / demo)",
        "sfreq": info["sfreq"],
        "duration_sec": duration,
        "n_channels": info["nchan"],
        "channel_counts": ch_counts,
        "sensor_locations_present": has_locs,
        "annotations_present": has_annot,
        "n_annotations": n_annot,
    }


def format_metadata_summary(meta: dict) -> str:
    """Plain-text summary for display in the app."""
    lines = [
        f"**File:** {meta['filename']}",
        f"**Sampling rate:** {meta['sfreq']} Hz",
        f"**Duration:** {meta['duration_sec']:.2f} s",
        f"**Channels:** {meta['n_channels']}",
        f"**By type:** {meta['channel_counts']}",
        f"**Sensor locations:** {'Yes' if meta['sensor_locations_present'] else 'No'}",
        f"**Annotations:** {'Yes' if meta['annotations_present'] else 'No'}",
    ]
    if meta.get("n_annotations", 0) > 0:
        lines.append(f"  (count: {meta['n_annotations']})")
    return "\n\n".join(lines)
