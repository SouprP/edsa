from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


def _load_pca_meta(data_dir: str | Path = "data") -> dict:
    """Wczytuje plik stage3_pca_meta.json z katalogu data/."""
    meta_path = Path(data_dir) / "stage3_pca_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono {meta_path}. Uruchom najpierw src/PCA/03_PCA.ipynb."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _load_pca_models(data_dir: str | Path = "data"):
    """Wczytuje dopasowane na train obiekty (StandardScaler, PCA)."""
    data_dir = Path(data_dir)
    meta = _load_pca_meta(data_dir)
    scaler = joblib.load(data_dir / meta["files"]["scaler"])
    pca = joblib.load(data_dir / meta["files"]["pca_model"])
    return scaler, pca


def load_pca_data(
    data_dir: str | Path = "data",
    use_pca: bool = True,
    n_components: int | None = None,
    post_fault_only: bool = True,
    return_meta: bool = False,
):
    """
    Wczytuje gotowe dane z etapu 3 do dalszego modelowania (np. klasyfikacja w etapie 4).

    Parametry:
        data_dir: katalog z plikami stage3_*.parquet i stage3_pca_meta.json.
        use_pca: True -> cechy PC1..PCk, False -> 52 cechy ustandaryzowane.
        n_components: liczba pierwszych składowych k (int, 1..52) albo None (wszystkie 52).
                      Ignorowane gdy use_pca=False.
        post_fault_only: jeśli True, filtruje zbiór testowy do sample >= 160.
        return_meta: jeśli True, zwraca dodatkowo ramki z kolumnami meta (train_meta, test_meta).
    """
    data_dir = Path(data_dir)
    meta = _load_pca_meta(data_dir)

    if use_pca:
        train_df = pd.read_parquet(data_dir / meta["files"]["train_pca"])
        test_df = pd.read_parquet(data_dir / meta["files"]["test_pca"])
        cols = meta["pc_cols"]

        if n_components is not None:
            if not 1 <= n_components <= len(cols):
                raise ValueError(f"n_components musi być z zakresu 1..{len(cols)}")
            cols = cols[:n_components]
    else:
        train_df = pd.read_parquet(data_dir / meta["files"]["train_std"])
        test_df = pd.read_parquet(data_dir / meta["files"]["test_std"])
        cols = meta["feature_cols"]

    if post_fault_only:
        test_df = test_df[test_df["sample"] >= meta["fault_start_sample_test"]].reset_index(drop=True)

    target_col = meta["target_col"]
    X_train = train_df[cols]
    y_train = train_df[target_col]
    X_test = test_df[cols]
    y_test = test_df[target_col]

    if return_meta:
        meta_cols = meta["meta_cols"]
        return X_train, y_train, X_test, y_test, train_df[meta_cols], test_df[meta_cols]

    return X_train, y_train, X_test, y_test

