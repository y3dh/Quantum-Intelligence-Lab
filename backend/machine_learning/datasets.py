"""Dataset loading and a single, shared preprocessing pipeline.

Every model (quantum or classical) in a given run receives *exactly* the same
processed arrays, produced as follows (all transforms fitted on the training
split only, to avoid test-set leakage):

1. Label encoding — exactly two classes are required (binary classification).
2. Stratified train/test split with a fixed seed.
3. Optional stratified sub-sampling of the training set (simulation cost
   grows linearly with the number of samples for VQC/QNN and quadratically for
   kernels).
4. StandardScaler → PCA to ``n_qubits`` components if there are more features
   than qubits → MinMax scaling to [0, π] (angle range for the encodings).
   Test features are clipped to [0, π].
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, make_blobs, make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = ROOT / "datasets" / "uploads"
SAMPLE_DIR = ROOT / "datasets" / "samples"
MAX_UPLOAD_ROWS = 20_000
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

BUILTIN = {
    "moons": "Two interleaving half-circles (sklearn make_moons, noise=0.15)",
    "circles": "Concentric circles (sklearn make_circles, noise=0.08, factor=0.5)",
    "xor": "Gaussian XOR: four clusters, label = sign(x1·x2)",
    "blobs": "Two Gaussian blobs (linearly separable)",
    "iris_binary": "Iris versicolor vs virginica (4 features)",
    "breast_cancer": "Wisconsin diagnostic breast cancer (30 features → PCA)",
}


@dataclass
class Prepared:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    class_names: list[str]
    info: dict = field(default_factory=dict)


def builtin_dataset(name: str, n_samples: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    if not 20 <= n_samples <= 5000:
        raise ValueError("n_samples must be in [20, 5000]")
    rng = np.random.default_rng(seed)
    if name == "moons":
        X, y = make_moons(n_samples, noise=0.15, random_state=seed)
        return X, y, ["x1", "x2"], ["0", "1"]
    if name == "circles":
        X, y = make_circles(n_samples, noise=0.08, factor=0.5, random_state=seed)
        return X, y, ["x1", "x2"], ["outer", "inner"]
    if name == "xor":
        centers = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]])
        lab = np.array([0, 0, 1, 1])
        idx = rng.integers(0, 4, n_samples)
        X = centers[idx] + rng.normal(0, 0.35, (n_samples, 2))
        return X, lab[idx], ["x1", "x2"], ["same-sign", "opposite-sign"]
    if name == "blobs":
        X, y = make_blobs(n_samples, centers=[[-1.5, -1], [1.5, 1]], cluster_std=0.9, random_state=seed)
        return X, y, ["x1", "x2"], ["0", "1"]
    if name == "iris_binary":
        d = load_iris()
        m = d.target > 0
        return d.data[m], d.target[m] - 1, list(d.feature_names), ["versicolor", "virginica"]
    if name == "breast_cancer":
        d = load_breast_cancer()
        return d.data, d.target, list(d.feature_names), list(d.target_names)
    raise ValueError(f"Unknown dataset '{name}'. Options: {list(BUILTIN)}")


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV file exceeds 5 MB limit")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:  # pandas raises many types
        raise ValueError(f"Could not parse CSV: {exc}") from exc
    if df.empty or df.shape[1] < 2:
        raise ValueError("CSV must contain a header row and at least two columns (features + label)")
    if len(df) > MAX_UPLOAD_ROWS:
        raise ValueError(f"CSV has {len(df)} rows; limit is {MAX_UPLOAD_ROWS}")
    return df


def describe_frame(df: pd.DataFrame) -> dict:
    cols = []
    for c in df.columns:
        s = df[c]
        cols.append({
            "name": str(c),
            "dtype": str(s.dtype),
            "numeric": bool(pd.api.types.is_numeric_dtype(s)),
            "n_unique": int(s.nunique()),
            "n_missing": int(s.isna().sum()),
        })
    return {"n_rows": int(len(df)), "columns": cols, "preview": df.head(8).astype(object).where(df.head(8).notna(), None).values.tolist()}


def frame_to_xy(df: pd.DataFrame, label_column: str, feature_columns: list[str] | None = None):
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' not found")
    feats = feature_columns or [c for c in df.columns if c != label_column and pd.api.types.is_numeric_dtype(df[c])]
    if not feats:
        raise ValueError("No numeric feature columns found")
    for c in feats:
        if c not in df.columns:
            raise ValueError(f"Feature column '{c}' not found")
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"Feature column '{c}' is not numeric")
    sub = df[feats + [label_column]].dropna()
    dropped = len(df) - len(sub)
    classes = sorted(sub[label_column].astype(str).unique())
    if len(classes) != 2:
        raise ValueError(f"Binary classification requires exactly 2 classes; label '{label_column}' has {len(classes)}")
    y = (sub[label_column].astype(str) == classes[1]).astype(int).to_numpy()
    X = sub[feats].to_numpy(dtype=float)
    return X, y, [str(f) for f in feats], classes, dropped


def prepare(X: np.ndarray, y: np.ndarray, feature_names: list[str], class_names: list[str], n_qubits: int,
            test_size: float = 0.3, seed: int = 0, max_train: int | None = 200) -> Prepared:
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be in [0.1, 0.5]")
    if not 1 <= n_qubits <= 10:
        raise ValueError("n_qubits must be in [1, 10]")
    if np.min(np.bincount(y)) < 4:
        raise ValueError("Each class needs at least 4 samples")
    if not np.all(np.isfinite(X)):
        raise ValueError("Features contain non-finite values")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    subsampled = False
    if max_train and len(ytr) > max_train:
        Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=max_train, stratify=ytr, random_state=seed)
        subsampled = True
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    pca_var = None
    names = feature_names
    if Xtr.shape[1] > n_qubits:
        pca = PCA(n_components=n_qubits, random_state=seed).fit(Xtr)
        Xtr, Xte = pca.transform(Xtr), pca.transform(Xte)
        pca_var = float(np.sum(pca.explained_variance_ratio_))
        names = [f"PC{i+1}" for i in range(n_qubits)]
    elif Xtr.shape[1] < n_qubits:
        raise ValueError(f"Dataset has {Xtr.shape[1]} features; choose n_qubits ≤ {Xtr.shape[1]}")
    mm = MinMaxScaler(feature_range=(0, np.pi)).fit(Xtr)
    Xtr = mm.transform(Xtr)
    Xte = np.clip(mm.transform(Xte), 0, np.pi)
    info = {
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "n_features_original": int(X.shape[1]), "n_features_used": int(Xtr.shape[1]),
        "pca_explained_variance": pca_var, "train_subsampled": subsampled,
        "class_balance_train": np.bincount(ytr, minlength=2).tolist(),
        "class_balance_test": np.bincount(yte, minlength=2).tolist(),
        "seed": seed, "test_size": test_size,
        "pipeline": "stratified split → StandardScaler → " + ("PCA → " if pca_var is not None else "") + "MinMax[0, π]",
    }
    return Prepared(Xtr, Xte, ytr, yte, names, class_names, info)


def load_source(source: dict, seed: int) -> tuple[np.ndarray, np.ndarray, list[str], list[str], str]:
    """source = {"type": "builtin", "name": ..., "n_samples": ...} or
                {"type": "upload", "dataset_id": int, "label_column": ..., "feature_columns": [...]}"""
    from ..storage import database as db

    if source.get("type", "builtin") == "builtin":
        name = source.get("name", "moons")
        X, y, f, c = builtin_dataset(name, int(source.get("n_samples", 200)), seed)
        return X, y, f, c, name
    ds = db.get_dataset(int(source["dataset_id"]))
    if ds is None:
        raise ValueError("Dataset not found")
    df = pd.read_csv(ds["path"])
    X, y, f, c, _ = frame_to_xy(df, source["label_column"], source.get("feature_columns") or None)
    return X, y, f, c, ds["name"]
