"""
analysis.py
===========
Miary jakości klasyfikacji i analiza błędnie sklasyfikowanych przypadków (etap 4).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.Classification.data_prep import CLASS_LABELS, CLASSES, SAMPLE_MINUTES, T_COL
from src.utils.data_loader import RUN_ID_COL


# ---------- Miary globalne i dla klas ----------


def overall_metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
    )
    _, _, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f,
        "f1_weighted": f_w,
    }


def per_class_metrics(y_true, y_pred) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    return pd.DataFrame(
        {"precision": p, "recall": r, "f1": f, "support": s},
        index=pd.Index([CLASS_LABELS[c] for c in CLASSES], name="class"),
    )


def confusion_df(y_true, y_pred, normalize: str | None = None) -> pd.DataFrame:
    labels = [CLASS_LABELS[c] for c in CLASSES]
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES, normalize=normalize)
    return pd.DataFrame(
        cm,
        index=pd.Index(labels, name="true"),
        columns=pd.Index(labels, name="pred"),
    )


# ---------- Analiza błędów ----------


def top_confusions(y_true, y_pred, n: int = 10) -> pd.DataFrame:
    """Najczęstsze pary (klasa rzeczywista -> klasa przewidziana), bez przekątnej."""
    counts = confusion_df(y_true, y_pred)
    rate = confusion_df(y_true, y_pred, normalize="true")
    rows = [
        {
            "true": t,
            "pred": p,
            "count": int(counts.loc[t, p]),
            "pct_of_true_class": 100 * rate.loc[t, p],
        }
        for t in counts.index
        for p in counts.columns
        if t != p and counts.loc[t, p] > 0
    ]
    return (
        pd.DataFrame(rows)
        .sort_values("count", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


def recall_vs_time(test_eval: pd.DataFrame, y_pred, bin_samples: int = 20) -> pd.DataFrame:
    """
    Odsetek poprawnych predykcji w funkcji czasu od wprowadzenia awarii.
    Dla klasy normalnej - względem tej samej chwili (próbka 160).
    Wynik: wiersze = przedziały czasu [h], kolumny = klasy.
    """
    df = pd.DataFrame(
        {
            "label": test_eval["label"].to_numpy(),
            "correct": test_eval["label"].to_numpy() == y_pred,
            "t_bin": (test_eval[T_COL].to_numpy() - 1) // bin_samples,
        }
    )
    table = df.groupby(["t_bin", "label"])["correct"].mean().unstack("label")
    table.index = (table.index + 0.5) * bin_samples * SAMPLE_MINUTES / 60  # środek przedziału [h]
    table.index.name = "hours_since_onset"
    table.columns = [CLASS_LABELS[c] for c in table.columns]
    return table


def per_run_accuracy(test_eval: pd.DataFrame, y_pred) -> pd.DataFrame:
    """Odsetek poprawnie sklasyfikowanych próbek w każdej symulacji testowej."""
    df = pd.DataFrame(
        {
            "run": test_eval[RUN_ID_COL].to_numpy(),
            "label": test_eval["label"].to_numpy(),
            "correct": test_eval["label"].to_numpy() == y_pred,
        }
    )
    out = df.groupby(["label", "run"])["correct"].mean().rename("accuracy").reset_index()
    out["class"] = out["label"].map(CLASS_LABELS)
    return out


def model_agreement(y_true, pred_a, pred_b, names=("kNN", "RF")) -> pd.DataFrame:
    """Udział próbek: obie metody poprawnie / tylko jedna / obie błędnie - dla każdej klasy."""
    a, b = pred_a == y_true, pred_b == y_true
    df = pd.DataFrame(
        {
            "class": pd.Series(y_true).map(CLASS_LABELS),
            "obie poprawnie": a & b,
            f"tylko {names[0]}": a & ~b,
            f"tylko {names[1]}": ~a & b,
            "obie błędnie": ~a & ~b,
        }
    )
    order = [CLASS_LABELS[c] for c in CLASSES]
    return 100 * df.groupby("class").mean().reindex(order)


def confidence_table(y_true, y_pred, proba) -> pd.DataFrame:
    """Maksymalne prawdopodobieństwo klasy dla poprawnych i błędnych predykcji."""
    return pd.DataFrame(
        {
            "confidence": proba.max(axis=1),
            "correct": y_true == y_pred,
            "class": pd.Series(y_true).map(CLASS_LABELS).to_numpy(),
        }
    )


def pre_onset_behaviour(test: pd.DataFrame, y_pred_all) -> pd.DataFrame:
    """
    Predykcje dla próbek z przebiegów awaryjnych sprzed wprowadzenia awarii
    (proces jest wtedy w stanie normalnym) - udział predykcji każdej klasy [%].
    """
    mask = test["faultNumber"].ne(0) & test[T_COL].le(0)
    df = pd.DataFrame(
        {
            "run_fault": test.loc[mask, "faultNumber"].map(CLASS_LABELS).to_numpy(),
            "pred": pd.Series(y_pred_all[mask.to_numpy()]).map(CLASS_LABELS).to_numpy(),
        }
    )
    table = 100 * pd.crosstab(df["run_fault"], df["pred"], normalize="index")
    order = [CLASS_LABELS[c] for c in CLASSES]
    return table.reindex(
        index=[o for o in order if o in table.index],
        columns=[o for o in order if o in table.columns],
    ).fillna(0.0)


def smooth_predictions(test: pd.DataFrame, y_pred_all, window: int) -> np.ndarray:
    """
    Przyczynowe głosowanie większościowe: predykcja w chwili t to najczęstsza klasa
    wśród ostatnich `window` predykcji w tej samej symulacji (tylko przeszłość, bez etykiet).
    Remisy rozstrzyga bieżąca predykcja.
    """
    if window <= 1:
        return np.asarray(y_pred_all)
    idx = {c: i for i, c in enumerate(CLASSES)}
    codes = np.vectorize(idx.get)(y_pred_all)
    onehot = np.zeros((len(codes), len(CLASSES)))
    onehot[np.arange(len(codes)), codes] = 1.0

    order = np.lexsort((test["sample"].to_numpy(), test[RUN_ID_COL].to_numpy()))
    sorted_onehot = pd.DataFrame(onehot[order])
    runs = test[RUN_ID_COL].to_numpy()[order]
    counts = (
        sorted_onehot.groupby(runs).rolling(window, min_periods=1).sum().to_numpy()
        + 1e-3 * onehot[order]
    )
    smoothed = np.empty(len(codes), dtype=int)
    smoothed[order] = np.asarray(CLASSES)[counts.argmax(axis=1)]
    return smoothed
