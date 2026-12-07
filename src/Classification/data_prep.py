"""Dane i pipeline'y do etapu 4 (klasyfikacja awarii TEP)."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.data_loader import RUN_ID_COL, get_feature_cols, load_tep
from src.utils.pca_loader import _load_pca_meta, _load_pca_models

_prep = importlib.import_module("src.Preprocessing.02_Preprocessing")

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache"
PCA_DIR = ROOT / "data"

FAULTS = [4, 6, 8, 13, 15]
CLASSES = [0] + FAULTS
N_RUNS = 30
SEED = 42

# Ostatnia próbka przed awarią: train po 1 h, test po 8 h (próbka co 3 min).
FAULT_ONSET = {"training": 20, "testing": 160}
SAMPLE_MINUTES = 3

CLASS_LABELS = {0: "Normal", 4: "F4", 6: "F6", 8: "F8", 13: "F13", 15: "F15"}
CLASS_DESCRIPTIONS = {
    0: "stan normalny",
    4: "temperatura wody chłodzącej reaktora (step)",
    6: "utrata dopływu składnika A (step)",
    8: "skład zasilania A, B, C (random)",
    13: "kinetyka reakcji (slow drift)",
    15: "zacinanie zaworu wody chłodzącej skraplacza (sticking)",
}

LABEL_COL = "label"
EVAL_COL = "is_eval"
T_COL = "t_since_onset"


@dataclass
class TEPData:
    train: pd.DataFrame
    test: pd.DataFrame
    feature_cols: list[str]

    @property
    def X_train(self) -> pd.DataFrame:
        return self.train[self.feature_cols]

    @property
    def y_train(self) -> np.ndarray:
        return self.train[LABEL_COL].to_numpy()

    @property
    def groups_train(self) -> np.ndarray:
        return self.train[RUN_ID_COL].to_numpy()

    @property
    def test_eval(self) -> pd.DataFrame:
        return self.test[self.test[EVAL_COL]]


def add_labels(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Próbki sprzed awarii w przebiegach awaryjnych nie wchodzą do uczenia ani oceny."""
    onset = FAULT_ONSET[split]
    out = df.copy()
    out[LABEL_COL] = out["faultNumber"].astype(int)
    out[T_COL] = out["sample"] - onset
    out[EVAL_COL] = ~(out["faultNumber"].ne(0) & out["sample"].le(onset))
    return out


def prepare_data() -> TEPData:
    train, test = load_tep(ROOT, FAULTS, n_runs=N_RUNS, seed=SEED, cache_dir=CACHE_DIR)
    features = get_feature_cols(train)

    # Mieszane float32/float64 spowalniają kNN w sklearn.
    train[features] = train[features].astype(np.float64)
    test[features] = test[features].astype(np.float64)

    missing = _prep.MissingValueHandler().fit(train, features)
    train, test = missing.transform(train), missing.transform(test)
    constants = _prep.ConstantFeatureRemover().fit(train, features)
    train, test = constants.transform(train), constants.transform(test)

    train = add_labels(train, "training")
    test = add_labels(test, "testing")
    train = train[train[EVAL_COL]].reset_index(drop=True)
    return TEPData(train=train, test=test.reset_index(drop=True), feature_cols=constants.kept)


class Stage3PCA(BaseEstimator, TransformerMixin):
    """Gotowe StandardScaler + PCA z etapu 3 (bez ponownego uczenia), pierwsze k składowych."""

    def __init__(self, n_components: int | None = None, data_dir: str | Path = PCA_DIR):
        self.n_components = n_components
        self.data_dir = data_dir

    def fit(self, X, y=None):
        meta = _load_pca_meta(self.data_dir)
        if isinstance(X, pd.DataFrame) and list(X.columns) != meta["feature_cols"]:
            raise ValueError("Kolumny danych nie zgadzają się z feature_cols z etapu 3.")
        self.scaler_, self.pca_ = _load_pca_models(self.data_dir)
        self.n_components_ = self.n_components or self.pca_.n_components_
        return self

    def transform(self, X):
        Z = self.pca_.transform(self.scaler_.transform(np.asarray(X, dtype=float)))
        return Z[:, : self.n_components_]


def build_pipeline(clf, pca: int | None = None) -> Pipeline:
    """pca=None: standaryzacja -> clf, pca=k: standaryzacja + k składowych PCA z etapu 3 -> clf."""
    if pca is None:
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    return Pipeline([("pca", Stage3PCA(pca)), ("clf", clf)])


def stage3_variance(data_dir: str | Path = PCA_DIR) -> tuple[np.ndarray, dict[int, int]]:
    """Skumulowana wariancja PCA z etapu 3 i liczba składowych dla progów (np. {80: 12})."""
    meta = _load_pca_meta(data_dir)
    _, pca = _load_pca_models(data_dir)
    thresholds = {int(p): int(k) for p, k in meta["k_thresholds"].items()}
    return np.cumsum(pca.explained_variance_ratio_), thresholds
