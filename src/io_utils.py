"""Load MEG FIF files with clean error handling."""

import warnings
from pathlib import Path
from typing import Optional, Tuple

import mne


def load_fif(path: str) -> Tuple[Optional["mne.io.Raw"], Optional[str]]:
    """
    Load a FIF file and return (Raw, None) on success or (None, error_message).
    """
    path = path.strip()
    if not path:
        return None, "No path provided."

    p = Path(path)
    if not p.exists():
        return None, f"File not found: {path}"

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning, module="mne")
            raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    except Exception as e:
        return None, f"Failed to load FIF: {e!s}"

    return raw, None
