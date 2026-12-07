"""Miary jakości i analiza błędów klasyfikacji (etap 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.Classification.data_prep import CLASS_LABELS, CLASSES, LABEL_COL, SAMPLE_MINUTES, T_COL
from src.utils.data_loader import RUN_ID_COL

CLASS_ORDER = [CLASS_LABELS[c] for c in CLASSES]


def overall_metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f,
    }


def per_class_metrics(y_true, y_pred) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return pd.DataFrame(
        {"precision": p, "recall": r, "f1": f, "support": s},
        index=pd.Index(CLASS_ORDER, name="class"),
    )


def confusion_df(y_true, y_pred, normalize: str | None = None) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES, normalize=normalize)
    return pd.DataFrame(
        cm, index=pd.Index(CLASS_ORDER, name="true"), columns=pd.Index(CLASS_ORDER, name="pred")
    )


def cv_knn(X, y, groups, cv, ks: list[int], weights: list[str]) -> pd.DataFrame:
    """CV dla kNN: sąsiedzi liczeni raz na fold, wszystkie (k, weights) oceniane na tej samej liście."""
    scores = {(k, w): {"f1": [], "acc": []} for k in ks for w in weights}
    for tr, va in cv.split(X, y, groups):
        scaler = StandardScaler().fit(X[tr])
        nn = NearestNeighbors(n_neighbors=max(ks), algorithm="brute", n_jobs=-1)
        nn.fit(scaler.transform(X[tr]))
        dist, ind = nn.kneighbors(scaler.transform(X[va]))
        neigh_labels = y[tr][ind]
        for k in ks:
            for w in weights:
                vote_w = np.ones((len(va), k)) if w == "uniform" else 1 / np.maximum(dist[:, :k], 1e-12)
                votes = np.stack([(vote_w * (neigh_labels[:, :k] == c)).sum(1) for c in CLASSES], 1)
                pred = np.asarray(CLASSES)[votes.argmax(1)]
                m = overall_metrics(y[va], pred)
                scores[(k, w)]["f1"].append(m["f1_macro"])
                scores[(k, w)]["acc"].append(m["accuracy"])
    return pd.DataFrame(
        [
            {
                "param_clf__n_neighbors": k,
                "param_clf__weights": w,
                "mean_test_f1_macro": np.mean(s["f1"]),
                "std_test_f1_macro": np.std(s["f1"]),
                "mean_test_accuracy": np.mean(s["acc"]),
            }
            for (k, w), s in scores.items()
        ]
    )


def top_confusions(y_true, y_pred, n: int = 10) -> pd.DataFrame:
    counts = confusion_df(y_true, y_pred)
    rate = confusion_df(y_true, y_pred, normalize="true")
    rows = [
        {"true": t, "pred": p, "count": int(counts.loc[t, p]), "% klasy": 100 * rate.loc[t, p]}
        for t in counts.index
        for p in counts.columns
        if t != p and counts.loc[t, p] > 0
    ]
    return pd.DataFrame(rows).sort_values("count", ascending=False).head(n).reset_index(drop=True)


def recall_vs_time(test_eval: pd.DataFrame, y_pred, bin_samples: int = 20) -> pd.DataFrame:
    """Odsetek poprawnych predykcji w przedziałach czasu od wprowadzenia awarii [h]."""
    df = pd.DataFrame(
        {
            "label": test_eval[LABEL_COL].to_numpy(),
            "correct": test_eval[LABEL_COL].to_numpy() == y_pred,
            "t_bin": (test_eval[T_COL].to_numpy() - 1) // bin_samples,
        }
    )
    table = df.groupby(["t_bin", "label"])["correct"].mean().unstack("label")
    table.index = (table.index + 0.5) * bin_samples * SAMPLE_MINUTES / 60
    table.index.name = "hours_since_onset"
    table.columns = [CLASS_LABELS[c] for c in table.columns]
    return table


def per_run_accuracy(test_eval: pd.DataFrame, y_pred) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "run": test_eval[RUN_ID_COL].to_numpy(),
            "label": test_eval[LABEL_COL].to_numpy(),
            "correct": test_eval[LABEL_COL].to_numpy() == y_pred,
        }
    )
    out = df.groupby(["label", "run"])["correct"].mean().rename("accuracy").reset_index()
    out["class"] = out["label"].map(CLASS_LABELS)
    return out


def model_agreement(y_true, pred_knn, pred_rf) -> pd.DataFrame:
    a, b = pred_knn == y_true, pred_rf == y_true
    df = pd.DataFrame(
        {
            "class": pd.Series(y_true).map(CLASS_LABELS),
            "obie poprawnie": a & b,
            "tylko kNN": a & ~b,
            "tylko RF": ~a & b,
            "obie błędnie": ~a & ~b,
        }
    )
    return 100 * df.groupby("class").mean().reindex(CLASS_ORDER)


def pre_onset_behaviour(test: pd.DataFrame, y_pred_all) -> pd.DataFrame:
    """Rozkład predykcji [%] dla próbek przebiegów awaryjnych sprzed wprowadzenia awarii."""
    mask = (test["faultNumber"].ne(0) & test[T_COL].le(0)).to_numpy()
    table = 100 * pd.crosstab(
        test.loc[mask, "faultNumber"].map(CLASS_LABELS).to_numpy(),
        pd.Series(y_pred_all[mask]).map(CLASS_LABELS).to_numpy(),
        normalize="index",
        rownames=["przebieg"],
        colnames=["predykcja"],
    )
    return table.reindex(
        index=[c for c in CLASS_ORDER if c in table.index],
        columns=[c for c in CLASS_ORDER if c in table.columns],
    ).fillna(0.0)


def smooth_predictions(test: pd.DataFrame, y_pred_all, window: int) -> np.ndarray:
    """Głosowanie większościowe z ostatnich `window` predykcji tej samej symulacji (tylko przeszłość)."""
    if window <= 1:
        return np.asarray(y_pred_all)
    codes = np.searchsorted(CLASSES, y_pred_all)
    onehot = np.eye(len(CLASSES))[codes]

    order = np.lexsort((test["sample"].to_numpy(), test[RUN_ID_COL].to_numpy()))
    runs = test[RUN_ID_COL].to_numpy()[order]
    counts = pd.DataFrame(onehot[order]).groupby(runs).rolling(window, min_periods=1).sum()
    # Remis rozstrzyga bieżąca predykcja.
    counts = counts.to_numpy() + 1e-3 * onehot[order]

    smoothed = np.empty(len(codes), dtype=int)
    smoothed[order] = np.asarray(CLASSES)[counts.argmax(axis=1)]
    return smoothed
