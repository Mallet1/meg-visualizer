#!/usr/bin/env python3
"""
Populate data/meg_data/ with sample data that mirrors the real data layout:

  data/meg_data/
  ├── CHB-MIT-dataset/chbmit/1.0.0/   (minimal EDF + metadata placeholders)
  └── St-Luke_MEGrawdata/             (MNE sample FIF files, renamed)

Run from repo root: python scripts/setup_sample_data.py
Requires: mne (same as main app).
"""

from pathlib import Path
import sys
import warnings

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data" / "meg_data"


def _make_minimal_raw_edf(n_channels=23, sfreq=256, duration_sec=60, has_seizure=False):
    """Build a minimal MNE Raw (EEG) and return it for EDF export."""
    import numpy as np
    import mne
    from mne.io import RawArray

    n_times = int(sfreq * duration_sec)
    ch_names = [f"EEG {i+1:02d}-REF" for i in range(n_channels)]
    rng = np.random.default_rng(42)
    data = rng.standard_normal((n_channels, n_times)) * 10.0
    if has_seizure:
        t0, t1 = int(30 * sfreq), int(45 * sfreq)
        data[:5, t0:t1] += 50 * np.sin(np.linspace(0, 4 * np.pi, t1 - t0))
    info = mne.create_info(ch_names, sfreq, "eeg")
    raw = RawArray(data.astype(np.float64), info, verbose=False)
    raw.set_meas_date(None)
    return raw


def create_st_luke_synthetic_fif():
    """Write synthetic MEG FIF files into St-Luke_MEGrawdata (no download)."""
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from src.demo_data import make_demo_raw
    except ImportError:
        print("Could not import make_demo_raw from src.demo_data")
        return False

    st_luke = DATA_ROOT / "St-Luke_MEGrawdata"
    andrew = st_luke / "Andrew_Sh"
    parker = st_luke / "Parker_In"
    andrew.mkdir(parents=True, exist_ok=True)
    parker.mkdir(parents=True, exist_ok=True)

    # Emulate your naming; use short duration for fast setup (app works with any length)
    duration = 90  # seconds — enough for sliding windows in the app
    andrew_specs = [
        ("4324035_epi3_5min_tsss.fif", duration),
        ("4324035_epi4_10min_tsss.fif", duration),
        ("43240435_epi2_10min_tsss.fif", duration),
    ]
    parker_specs = [
        ("4532774_epi1_15min_raw_tsss.fif", duration),
        ("4532774_epi2_SZ_raw_tsss.fif", duration),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # MNE filename convention
        for name, duration_sec in andrew_specs:
            raw = make_demo_raw(duration_sec=duration_sec)
            dst = andrew / name
            raw.save(dst, overwrite=True, verbose=False)
            print("  ", dst.relative_to(REPO_ROOT))

        for name, duration_sec in parker_specs:
            raw = make_demo_raw(duration_sec=duration_sec)
            dst = parker / name
            raw.save(dst, overwrite=True, verbose=False)
            print("  ", dst.relative_to(REPO_ROOT))

    return True


def _write_chbmit_metadata(chb_root: Path, chb01: Path, chb02: Path):
    """Write CHB-MIT metadata files (no EDF)."""
    (chb01 / "chb01-summary.txt").write_text("Summary for chb01 (sample data)\n")
    (chb02 / "chb02-summary.txt").write_text("Summary for chb02 (sample data)\n")
    (chb01 / "index.html").write_text("<html><body>chb01</body></html>\n")
    (chb02 / "index.html").write_text("<html><body>chb02</body></html>\n")
    (chb_root / "ANNOTATORS").write_text("sample\n")
    (chb_root / "RECORDS").write_text("chb01/chb01_01.edf\nchb01/chb01_02.edf\nchb01/chb01_03.edf\nchb01/chb01_04.edf\nchb01/chb01_05.edf\nchb02/chb02_01.edf\nchb02/chb02_02.edf\nchb02/chb02_03.edf\n")
    (chb_root / "RECORDS-WITH-SEIZURES").write_text("chb01/chb01_03.edf\nchb01/chb01_04.edf\nchb02/chb02_02.edf\n")
    (chb_root / "SUBJECT-INFO").write_text("chb01 F 11\nchb02 M 9\n")
    (chb_root / "index.html").write_text("<html><body>CHB-MIT sample</body></html>\n")
    (chb_root / "SHA256SUMS.txt").write_text("# Placeholder\n")


def create_chbmit_minimal_edf():
    """Create minimal valid EDF files (via MNE export) and metadata to mirror CHB-MIT layout."""
    try:
        import mne
        mne.export.export_raw  # ensure export exists
    except (ImportError, AttributeError):
        print("MNE export not available; skipping CHB-MIT structure.")
        return False

    chb_root = DATA_ROOT / "CHB-MIT-dataset" / "chbmit" / "1.0.0"
    chb01 = chb_root / "chb01"
    chb02 = chb_root / "chb02"
    chb01.mkdir(parents=True, exist_ok=True)
    chb02.mkdir(parents=True, exist_ok=True)

    def write_edf(fpath: Path, has_seizure: bool = False):
        raw = _make_minimal_raw_edf(duration_sec=60, has_seizure=has_seizure)
        mne.export.export_raw(str(fpath), raw, fmt="edf", overwrite=True)

    try:
        # chb01: a few files, some with seizure placeholder
        for idx, name in enumerate(["chb01_01.edf", "chb01_02.edf", "chb01_03.edf", "chb01_04.edf", "chb01_05.edf"], start=1):
            write_edf(chb01 / name, has_seizure=(idx in (3, 4)))
            print("  ", (chb01 / name).relative_to(REPO_ROOT))
        for name in ["chb01_03.edf.seizures", "chb01_04.edf.seizures"]:
            (chb01 / name).write_text("0.0 15.0\n")
            print("  ", (chb01 / name).relative_to(REPO_ROOT))
        # chb02
        for idx, name in enumerate(["chb02_01.edf", "chb02_02.edf", "chb02_03.edf"], start=1):
            write_edf(chb02 / name, has_seizure=(idx == 2))
            print("  ", (chb02 / name).relative_to(REPO_ROOT))
        (chb02 / "chb02_02.edf.seizures").write_text("0.0 12.0\n")
    except RuntimeError as e:
        if "edfio" in str(e).lower():
            print("EDF export requires: pip install edfio")
            print("Creating CHB-MIT folder structure and metadata only (no .edf files).")
        else:
            raise

    _write_chbmit_metadata(chb_root, chb01, chb02)
    return True


def main():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    print("Populating data/meg_data/ ...")
    print("St-Luke_MEGrawdata (synthetic FIF):")
    if not create_st_luke_synthetic_fif():
        sys.exit(1)
    print("CHB-MIT-dataset (minimal EDF + placeholders):")
    create_chbmit_minimal_edf()
    print("Done. Use path to a FIF under data/meg_data/St-Luke_MEGrawdata/ in the app.")


if __name__ == "__main__":
    main()
