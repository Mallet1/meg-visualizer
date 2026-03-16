# MEG Seizure Explorer — MVP Definition & Plan

**Target:** Master's research project, software-first deliverable.  
**Deadline:** Mid-May.  
**Scope:** Exploratory seizure-focused MEG visualization (FIF only for MVP), no prediction/classification.

---

## 1. Tightly scoped MVP definition

**One-sentence MVP:**  
A Streamlit app that loads a single FIF file, builds fixed-size sliding windows, computes simple per-window heuristic features, ranks “suspicious” windows, and lets the user inspect raw traces and PSD for a selected window and explore windows in a 2D embedding (PCA).

**In scope:**
- Single FIF file per session (no batch/multi-file in MVP).
- Fixed window length (e.g. 10–30 s), fixed step (e.g. 50% overlap); no adaptive segmentation.
- Heuristic features only: e.g. band power (delta/theta/alpha/beta/gamma), variance, line-length–like metric; no learned features.
- “Suspicious” = ranked by a simple rule (e.g. high power in a chosen band, or deviation from baseline); no seizure detector.
- One selected window at a time for trace + PSD views.
- One 2D embedding (PCA) of windows; points clickable to select window.
- Metadata summary: file info, channels, duration, basic dig/headshape mention.

**Out of scope for MVP:**
- EEG/EDF, multi-modal, multiple files, annotations editor, source imaging, connectivity, machine-learning models, deployment/HTTPS.

---

## 2. Best final app concept for this timeline

**Final app (by mid-May):**  
“MEG Seizure Explorer” — a single-page or minimal multi-tab Streamlit app where a user:

1. **Loads** one FIF file (file picker or path).
2. **Sees** a short metadata summary (duration, channel count, types, sampling rate).
3. **Configures** window length and step (with safe defaults).
4. **Generates** windows and features; sees a **ranked table** of suspicious windows (e.g. top N by chosen heuristic).
5. **Selects** a window (from table or from 2D plot); then sees:
   - **Raw traces** (subset of channels, optional Picks) for that window.
   - **PSD** (average or per-channel) for that window.
6. **Explores** a **2D PCA plot** of windows; clicking a point sets the selected window and updates trace/PSD.

Optional but low-cost: a small “baseline” selector (e.g. first N minutes) to normalize or compare features.  
No tabs required if everything fits on one scrollable page; use tabs only if the UI feels crowded.

---

## 3. Core Phase 1 features (by priority)

| Priority | Feature | Why first |
|----------|---------|-----------|
| 1 | Load FIF + metadata summary | Foundation; validates MNE and data early. |
| 2 | Sliding windows (fixed length/step) | Required for all downstream steps. |
| 3 | Per-window heuristic features | Enables ranking and embedding. |
| 4 | Ranked “suspicious” windows table | Core deliverable: actionable list. |
| 5 | Raw trace viewer for selected window | Primary inspection; use MNE + Plotly or matplotlib. |
| 6 | PSD for selected window | Complements traces; standard MNE PSD. |
| 7 | 2D PCA embedding of windows | Linked view; click point → set selected window. |
| 8 | Wire selection from table/plot to trace+PSD | Single source of truth for “selected window”. |

**Stretch (only if time):** Baseline region for relative power / simple normalization; channel picker (mags/grads) for traces.

---

## 4. Explicitly deferred (post-MVP / later phase)

- **EEG / EDF** — Add only after FIF pipeline is stable and documented.
- **Multiple files / batch** — Single file only for MVP.
- **Seizure onset/offset annotations** — No annotation editor or detector; optional read-only display later.
- **Source localization / inverse solutions** — Out of scope.
- **Connectivity / coherence** — Out of scope.
- **Learned features / classifiers** — No models.
- **Real-time or streaming** — Offline only.
- **User accounts / auth / multi-tenant** — Single-user local app.
- **Production deployment (HTTPS, etc.)** — Local run only for MVP; server move is “same code, different host”.

---

## 5. Project folder structure

```
meg-tool/
├── README.md
├── requirements.txt
├── .env.example                 # optional: paths, no secrets needed for MVP
├── app/
│   ├── __init__.py
│   ├── main.py                  # Streamlit entry (streamlit run app/main.py)
│   ├── pages/                   # optional: if using Streamlit multipage
│   │   └── (none for MVP; keep single page)
│   ├── components/              # UI building blocks
│   │   ├── __init__.py
│   │   ├── metadata.py          # metadata summary widget
│   │   ├── table.py             # ranked windows table
│   │   └── plots.py             # trace, PSD, embedding
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_fif.py          # load FIF, basic validation
│   │   └── windows.py           # sliding windows, feature computation
│   └── utils/
│       ├── __init__.py
│       └── config.py            # defaults (window len, step, bands)
├── data/                        # .gitignore; local test data
│   └── mock/                    # synthetic or small FIF for dev
├── docs/
│   ├── MVP_DEFINITION.md        # this file
│   └── (optional) USER_GUIDE.md
└── tests/
    ├── __init__.py
    ├── test_load_fif.py
    ├── test_windows.py
    └── test_features.py
```

Keep `app/` flat enough that “data loading → windows → features → UI” is easy to follow. No “plugins” or “backends” for MVP.

---

## 6. Phased implementation plan

**Phase 0 — Setup (≈0.5 day)**  
- Repo, `requirements.txt` (streamlit, mne, plotly, numpy, pandas, scipy, scikit-learn), virtualenv.  
- `app/main.py` that runs and shows a title + file upload or path input.  
- Placeholder for “load FIF” so the app runs without real data (e.g. mock or skip).

**Phase 1 — Data & windows (≈1–2 days)**  
- Implement `load_fif`: read FIF, return raw; handle missing annotations gracefully.  
- Implement sliding windows: fixed length/step, return list of (start, end) or Raw slices.  
- Add metadata summary in UI (duration, channels, sfreq).  
- Use synthetic/small FIF or MNE sample data for tests.

**Phase 2 — Features & ranking (≈1–2 days)**  
- Compute per-window features (band powers, variance, simple line-length).  
- Build ranked table (sort by chosen heuristic); display in Streamlit.  
- No embedding yet; selection = pick from table.

**Phase 3 — Inspection views (≈1–2 days)**  
- Raw trace plot for selected window (channel subset; Plotly or matplotlib).  
- PSD for selected window (MNE `compute_psd` → plot).  
- Wire table selection → update trace + PSD.

**Phase 4 — Embedding & linked view (≈1 day)**  
- PCA on feature matrix (or standardized); 2D scatter in Plotly.  
- Click point → set selected window → refresh trace + PSD.  
- One source of truth: “selected window index” drives all views.

**Phase 5 — Polish & doc (≈0.5–1 day)**  
- Defaults, tooltips, short README and optional USER_GUIDE.  
- Test with one real FIF if available; document “no patient data in repo”.

**Buffer:** Keep ~1–2 weeks before deadline for fixes, feedback, and write-up. Do not add new features in the last two weeks.

---

## 7. Biggest risks (time wasters / scope creep)

| Risk | Mitigation |
|------|------------|
| **Real FIFs unavailable** | Use MNE `mne.datasets.sample.data_path()` or generate minimal FIF with `mne.io.RawArray` + `mne.create_info` so all code paths run. |
| **Tuning features/heuristics** | Define 1–2 simple rules (e.g. “theta power” or “variance”) and stick to them; document as “exploratory” not validated. |
| **UI complexity** | Single page, minimal tabs; avoid “dashboard of dashboards”. |
| **Embedding interpretation** | Treat PCA as “visualization only”; no narrative that axes “mean” something clinical. |
| **Scope creep** | Strict “no EDF, no model, no sources” until MVP is done and documented. |
| **Over-engineering** | No abstract “pipeline” framework; no plugin system; flat, obvious code. |

---

## 8. Recommendations for first-pass success

- **Use MNE sample data first:** `mne.datasets.sample.data_path()` gives a real FIF; use it for integration tests and demos. Add a tiny synthetic FIF only if you need known “suspicious” segments.  
- **Lock window/step defaults:** e.g. 20 s length, 10 s step; expose as inputs but don’t spend time optimizing.  
- **One heuristic to rank:** e.g. variance or theta power; second heuristic only if Phase 2 is done early.  
- **Plotly for interactivity:** Use Plotly for the 2D scatter (click) and optionally for traces; matplotlib is fine for PSD if simpler.  
- **Cache expensive steps:** Use `@st.cache_data` on load_fif and on window/feature computation keyed by (path, window_len, step); invalidate on file or param change.  
- **Channel subset for traces:** Plot mags or grads only, or first N channels, to keep the trace view fast and readable.  
- **No patient data in repo:** Keep `data/` in `.gitignore`; document in README that the app is for local/secured data.  
- **Run early:** Get “load FIF → show duration” in the browser on day 1; then add one slice at a time.

---

*Document version: 1.0. No code generated; implementation to follow from this plan.*
