# MEG Seizure Explorer

Seizure-focused exploratory MEG visualization tool. Load a FIF file (or use demo data), split into sliding windows, compute heuristic features, rank windows by a simple suspiciousness score, and compare suspicious vs baseline windows with raw traces, PSD, time–frequency, 2D/3D sensor views, topomaps, and PCA embedding.

## Setup

```bash
cd meg-tool
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional: `pip install kaleido` to export plots as PNG from the Overview tab.

## Run

```bash
streamlit run app/streamlit_app.py
```

The app opens in your browser. Use **Demo mode** (sidebar) when no FIF file is available. With a file, upload it or type a path in **Or path to FIF file** and press **Enter** to load. Invalid paths show an error in the main area.

## Usage

- **Sidebar — Window selection:** Set **Suspicious window** (rank 1 = highest score) and **Comparison / baseline window** (e.g. a low rank). These drive the Compare tab and the embedding highlight.
- **Overview:** Metadata, expandable **Methods & limitations** text, ranked window table, recording summary, full feature table CSV download, selected-window summary CSV, and optional plot export (PSD or embedding as PNG if kaleido is installed).
- **Compare windows:** Side-by-side view of suspicious vs comparison window: raw traces, PSD, and key feature values.
- **Raw traces:** Multichannel raw for the selected (suspicious) window.
- **Spectral:** Mean PSD for the selected window.
- **Time–frequency:** Spectrogram for the selected window (mean over first MEG mag channels).
- **Topomap:** Interactive Plotly topomap of theta (4–8 Hz) band power (hover, zoom, pan) with color bar and log-scaled power for contrast; otherwise a short message when positions are missing.
- **3D sensors:** Interactive Plotly **3D scatter** of MEG coil locations from the FIF, colored by the same theta-band power as Topomap (rotate/zoom). Not a cortical brain mesh—no source imaging.
- **Spatial dynamics:** Interactive Plotly **sensor-space** map with a time slider inside the selected window; **log₁₀ RMS** scaling and window-wide percentile limits for contrast. Hover/zoom/pan like the Topomap tab. Skipped when positions or layout are unavailable.
- **Embedding:** 2D PCA of windows colored by score; red = suspicious, blue = comparison.

## Project layout

- `app/streamlit_app.py` — Streamlit entrypoint and UI
- `src/` — Data loading, windowing, features, scoring, embedding, metadata, plotting, methods text
- `src/spatial_frames.py`, `src/spatial_limits.py`, `src/spatial_prep.py` — Spatial dynamics helpers (keep these files together when syncing)
- `README.md`, `requirements.txt`

## Data

- **Demo mode:** Synthetic MEG-like data; no file required.
- **Real data:** Use local FIF files only. Do not commit patient data; keep `data/` in `.gitignore` if you add it.
- **Real MEG (MNE sample):** Run once: `python -c "import mne; mne.datasets.sample.data_path()"`. Then in the app, turn off Demo mode and set the path to `…/MNE-sample-data/MEG/sample/sample_audvis_raw.fif` and press Enter.

### Sample data (same layout as real data)

From repo root:

```bash
python scripts/setup_sample_data.py
```

This creates synthetic FIFs under `data/meg_data/St-Luke_MEGrawdata/` and optional CHB-MIT layout under `data/meg_data/CHB-MIT-dataset/`.

## Scope

- FIF loading, metadata, sliding windows, per-window features (RMS, variance, kurtosis, line length), suspiciousness score and ranking
- Comparison workflow (suspicious vs baseline), raw traces, PSD, time–frequency spectrogram, MEG band-power topomap, interactive 3D sensor scatter (when 3D positions exist), time-scrubbable sensor-space spatial map, 2D PCA embedding
- Export: full feature table CSV, selected-window summary CSV, optional PNG export of PSD/embedding (with kaleido)
- No EDF support, no source localization, no seizure detection or classification
