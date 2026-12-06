"""
data_prep.py
============
Przygotowanie danych do etapu 4 (klasyfikacja awarii).

Kolejność kroków (zgodnie z etapem 2 - Preprocessing):
    1. wczytanie tych samych symulacji co w etapach 1-2 (load_tep, cache),
    2. uzupełnianie braków i usuwanie zmiennych stałych (parametry z danych treningowych),
    3. etykiety klas: faultNumber, z uwzględnieniem momentu rozpoczęcia awarii,
    4. pipeline: StandardScaler (fit na train) -> [PCA] -> klasyfikator.

Standaryzacja jest częścią pipeline'u sklearn, dzięki czemu w walidacji krzyżowej
parametry skalowania są wyznaczane tylko na foldach treningowych (brak przecieku).
Dla całego zbioru treningowego daje to dokładnie ten sam StandardScaler co
fit_scalers(...)["standard"] z etapu 2 (fit na wszystkich klasach treningowych).

Dane po PCA
-----------
Pipeline obsługuje trzy przestrzenie cech:
    * pca=None                  - 52 ustandaryzowane zmienne procesowe,
    * pca=<int | float>         - PCA dopasowane tutaj na danych treningowych
                                  (int: liczba składowych, float: udział wariancji, np. 0.8),
    * pca=<ścieżka .joblib>     - gotowy, dopasowany model PCA (np. od drugiej osoby z pary).

Kontrakt dla zewnętrznego modelu PCA (plik .joblib):
    joblib.dump(pca, "cache/pca_model.joblib")
gdzie `pca` to dopasowany obiekt z metodą .transform() (np. sklearn.decomposition.PCA),
wyznaczony na USTANDARYZOWANYCH danych TRENINGOWYCH, z kolumnami w kolejności
get_feature_cols() (xmeas_1..xmeas_41, xmv_1..xmv_11). Model nie jest ponownie dopasowywany.
Można też zapisać cały sklearn Pipeline (StandardScaler -> PCA) dopasowany na surowych
danych treningowych - wtedy standaryzacja z tego pipeline'u zastępuje naszą.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.data_loader import RUN_ID_COL, get_feature_cols, load_tep

# Moduł etapu 2 ma nazwę zaczynającą się od cyfry, więc importujemy go przez importlib.
_prep = importlib.import_module("src.Preprocessing.02_Preprocessing")
MissingValueHandler = _prep.MissingValueHandler
ConstantFeatureRemover = _prep.ConstantFeatureRemover

# --------------------------------------------------------------------------------------
# Konfiguracja eksperymentu (ta sama co w etapach 1-2)
# --------------------------------------------------------------------------------------
DATA_DIR = Path(".")
CACHE_DIR = Path("cache")
FAULTS = [4, 6, 8, 13, 15]
CLASSES = [0] + FAULTS
N_RUNS = 30
SEED = 42

# Ostatnia próbka przed wprowadzeniem awarii (awaria działa od próbki onset + 1).
# Training: po 1 h (20 próbek po 3 min), testing: po 8 h (160 próbek).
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
EVAL_COL = "is_eval"  # czy próbka wchodzi do oceny (etykieta jednoznaczna)
T_COL = "t_since_onset"  # liczba próbek od wprowadzenia awarii


@dataclass
class TEPData:
    train: pd.DataFrame  # tylko próbki użyte do uczenia
    test: pd.DataFrame  # wszystkie próbki testowe (ocena na test[EVAL_COL])
    feature_cols: list[str]
    dropped_constant: list[str] = field(default_factory=list)
    pre_fault: str = "drop"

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


def add_labels(df: pd.DataFrame, split: str, pre_fault: str = "drop") -> pd.DataFrame:
    """
    Dodaje etykietę klasy i maskę oceny.

    W przebiegach awaryjnych próbki sprzed wprowadzenia awarii przedstawiają w praktyce
    stan normalny. Etykieta faultNumber byłaby dla nich błędna (szum etykiet), dlatego:
        pre_fault="drop"    - próbki te nie są używane do uczenia ani do oceny (domyślnie),
        pre_fault="relabel" - próbki te dostają etykietę 0 (stan normalny).
    """
    if pre_fault not in {"drop", "relabel"}:
        raise ValueError("pre_fault musi być 'drop' lub 'relabel'")

    onset = FAULT_ONSET[split]
    out = df.copy()
    pre = out["faultNumber"].ne(0) & out["sample"].le(onset)

    out[LABEL_COL] = out["faultNumber"].astype(int)
    out[T_COL] = out["sample"] - onset
    if pre_fault == "relabel":
        out.loc[pre, LABEL_COL] = 0
        out[EVAL_COL] = True
    else:
        out[EVAL_COL] = ~pre
    return out


def prepare_data(pre_fault: str = "drop") -> TEPData:
    """Wczytuje dane, stosuje preprocessing z etapu 2 i przygotowuje etykiety."""
    train, test = load_tep(DATA_DIR, FAULTS, n_runs=N_RUNS, seed=SEED, cache_dir=CACHE_DIR)
    feature_cols = get_feature_cols(train)

    # load_tep zwraca train jako float64, a test jako float32; przy mieszanych typach
    # kNN w sklearn korzysta z wielokrotnie wolniejszej ścieżki liczenia odległości.
    train[feature_cols] = train[feature_cols].astype(np.float64)
    test[feature_cols] = test[feature_cols].astype(np.float64)

    # Parametry preprocessingu wyznaczane wyłącznie na danych treningowych.
    missing = MissingValueHandler().fit(train, feature_cols)
    train, test = missing.transform(train), missing.transform(test)

    constants = ConstantFeatureRemover().fit(train, feature_cols)
    train, test = constants.transform(train), constants.transform(test)

    train = add_labels(train, "training", pre_fault)
    test = add_labels(test, "testing", pre_fault)
    train = train[train[EVAL_COL]].reset_index(drop=True)

    return TEPData(
        train=train,
        test=test.reset_index(drop=True),
        feature_cols=constants.kept,
        dropped_constant=constants.dropped,
        pre_fault=pre_fault,
    )


# --------------------------------------------------------------------------------------
# Pipeline: standaryzacja -> [PCA] -> klasyfikator
# --------------------------------------------------------------------------------------
class PrefittedTransformer(BaseEstimator, TransformerMixin):
    """Opakowanie gotowego (dopasowanego) modelu, np. PCA zapisanego przez joblib.

    fit() tylko wczytuje model - nie jest on ponownie uczony.
    """

    def __init__(self, path: str | Path):
        self.path = path

    def fit(self, X, y=None):
        self.model_ = joblib.load(self.path)
        n_in = getattr(self.model_, "n_features_in_", None)
        if n_in is not None and n_in != np.asarray(X).shape[1]:
            raise ValueError(
                f"Model {self.path} oczekuje {n_in} cech, a dane mają {np.asarray(X).shape[1]}."
            )
        last = self.model_.steps[-1][1] if isinstance(self.model_, Pipeline) else self.model_
        self.n_components_ = getattr(last, "n_components_", None)
        return self

    def transform(self, X):
        return self.model_.transform(X)


def make_reducer(pca):
    """None -> brak redukcji, int/float -> PCA dopasowane tutaj, str/Path -> gotowy model."""
    if pca is None:
        return "passthrough"
    if isinstance(pca, (str, Path)):
        return PrefittedTransformer(pca)
    return PCA(n_components=pca, random_state=SEED)


def contains_scaler(path: str | Path) -> bool:
    """Czy zapisany model to pipeline z własną standaryzacją (np. scaler + PCA)."""
    model = joblib.load(path)
    return isinstance(model, Pipeline) and any(
        isinstance(step, StandardScaler) for _, step in model.steps
    )


def build_pipeline(clf, pca=None) -> Pipeline:
    # Zewnętrzny pipeline ze scalerem dostaje dane surowe - bez podwójnej standaryzacji.
    external_scaled = isinstance(pca, (str, Path)) and contains_scaler(pca)
    return Pipeline(
        [
            ("scaler", "passthrough" if external_scaled else StandardScaler()),
            ("pca", make_reducer(pca)),
            ("clf", clf),
        ]
    )


def explained_variance_curve(X_train: pd.DataFrame) -> np.ndarray:
    """Skumulowana wyjaśniona wariancja PCA na ustandaryzowanych danych treningowych."""
    Z = StandardScaler().fit_transform(X_train.to_numpy(dtype=float))
    return np.cumsum(PCA(random_state=SEED).fit(Z).explained_variance_ratio_)


def n_components_for(cumvar: np.ndarray, threshold: float) -> int:
    return int(np.searchsorted(cumvar, threshold) + 1)
