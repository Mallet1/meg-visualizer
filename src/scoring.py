"""Suspicious-window score: normalize features and combine into one rankable score."""

import pandas as pd


def add_suspiciousness_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize feature columns (z-score) and add a combined 'score' column.
    Formula: score = mean of z-scores of (rms, variance, kurtosis, line_length).
    Higher score = more "suspicious" (e.g. higher variance, higher line length).
    Returns a copy with 'score' and 'rank' columns; sorted by score descending.
    """
    feature_cols = ["rms", "variance", "kurtosis", "line_length"]
    out = df.copy()
    for col in feature_cols:
        if col not in out.columns:
            continue
        mean = out[col].mean()
        std = out[col].std()
        if std > 0:
            out[f"{col}_z"] = (out[col] - mean) / std
        else:
            out[f"{col}_z"] = 0.0

    z_cols = [f"{c}_z" for c in feature_cols if f"{c}_z" in out.columns]
    if z_cols:
        out["score"] = out[z_cols].mean(axis=1)
    else:
        out["score"] = 0.0

    out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
    out = out.sort_values("score", ascending=False).reset_index(drop=True)
    return out
