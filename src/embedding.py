"""2D PCA embedding of windows from feature table."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def compute_embedding(
    df: pd.DataFrame,
    feature_cols: list = None,
    n_components: int = 2,
) -> pd.DataFrame:
    """
    Run PCA on feature columns and attach pc1, pc2 to a copy of the dataframe.
    feature_cols: e.g. ['rms','variance','kurtosis','line_length']. If None, use these.
    """
    if feature_cols is None:
        feature_cols = ["rms", "variance", "kurtosis", "line_length"]
    available = [c for c in feature_cols if c in df.columns]
    if not available:
        out = df.copy()
        out["pc1"] = 0.0
        out["pc2"] = 0.0
        return out

    X = np.nan_to_num(
        df[available].values.astype(np.float64),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=min(n_components, X_scaled.shape[1], X_scaled.shape[0]))
    coords = pca.fit_transform(X_scaled)

    out = df.copy()
    out["pc1"] = coords[:, 0]
    out["pc2"] = coords[:, 1] if coords.shape[1] > 1 else 0.0
    return out
