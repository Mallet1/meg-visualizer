"""Method description for transparency and documentation in the app."""

METHODS_SECTION = """
**How windows are generated**  
The recording is split into fixed-length, sliding windows. You set the window length (seconds) and step (seconds). Each window is a contiguous segment; windows can overlap. Only full windows that fit within the recording are used.

**Features computed per window**  
For each window we compute four heuristic features (averaged across channels):  
- **RMS** — root-mean-square amplitude  
- **Variance** — temporal variance  
- **Kurtosis** — excess kurtosis (tail heaviness) along time  
- **Line length** — sum of absolute successive differences (complexity)

**Suspiciousness score**  
Each feature is z-scored across all windows. The suspiciousness score is the **mean of these z-scores**. Higher score means the window is relatively high in RMS, variance, kurtosis, and line length. Windows are ranked by this score (rank 1 = highest score). This is exploratory only: it does not detect seizures and is not validated for clinical use.

**Topomap tab**  
Shows an **interactive** (Plotly) interpolated sensor-space map of **theta-band (4–8 Hz) PSD** for a short time slice within the selected window. **Frame length** and **time** sliders control the slice; colors use **log₁₀(power)** with limits from percentiles sampled across the window. This is **not** cortical source imaging.

**3D sensors tab**  
Shows **interactive** 3D positions of MEG coils from the FIF (meters, head-related coordinates), colored by the same **theta-band PSD** as the Topomap tab. Rotate/zoom with the mouse. This is a **sensor helmet**, not a reconstructed cortical surface (no MRI surface mesh, no minimum-norm / dSPM source map).

**Limitations**  
- No seizure detection or classification; the score is a heuristic ranking.  
- Single recording per session; no cross-subject comparison.  
- No source localization or connectivity.  
- Spatial maps require MEG sensor positions and a layout MNE can match; they are **sensor-space fields**, not brain activity maps.  
- Suitable for exploratory inspection and comparison of candidate vs baseline windows.
"""
