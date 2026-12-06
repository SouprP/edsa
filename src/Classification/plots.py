"""
plots.py
========
Wykresy do etapu 4 (klasyfikacja awarii).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.Classification.data_prep import CLASS_LABELS, CLASSES, FAULT_ONSET, SAMPLE_MINUTES

MODEL_COLORS = {"kNN": "tab:blue", "RF": "tab:green"}
CLASS_ORDER = [CLASS_LABELS[c] for c in CLASSES]
CLASS_PALETTE = dict(zip(CLASS_ORDER, sns.color_palette("tab10", len(CLASS_ORDER))))


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------- Dobór hiperparametrów ----------


def plot_knn_tuning(cv_results: pd.DataFrame, best_k: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for weights, grp in cv_results.groupby("param_clf__weights"):
        grp = grp.sort_values("param_clf__n_neighbors")
        k = grp["param_clf__n_neighbors"].astype(int)
        m, s = grp["mean_test_f1_macro"], grp["std_test_f1_macro"]
        ax.plot(k, m, marker="o", label=f"weights={weights}")
        ax.fill_between(k, m - s, m + s, alpha=0.2)
    ax.axvline(best_k, color="gray", ls="--", lw=1, label=f"wybrane k={best_k}")
    ax.set_xscale("log")
    ax.set_xlabel("liczba sąsiadów k (skala log)")
    ax.set_ylabel("F1 (macro) – CV")
    ax.set_title("kNN: walidacja krzyżowa (StratifiedGroupKFold po symulacjach)")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_rf_tuning(cv_results: pd.DataFrame, path: Path) -> None:
    df = cv_results.copy()
    param_cols = [c for c in df.columns if c.startswith("param_clf__")]
    df["config"] = df[param_cols].astype(str).apply(
        lambda r: ", ".join(f"{c.replace('param_clf__', '')}={v}" for c, v in r.items()),
        axis=1,
    )
    df = df.sort_values("mean_test_f1_macro")
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(df) + 1.5))
    ax.barh(df["config"], df["mean_test_f1_macro"], xerr=df["std_test_f1_macro"],
            color=MODEL_COLORS["RF"], alpha=0.8)
    lo = (df["mean_test_f1_macro"] - df["std_test_f1_macro"]).min()
    ax.set_xlim(max(0, lo - 0.02), min(1, df["mean_test_f1_macro"].max() + 0.03))
    ax.set_xlabel("F1 (macro) – CV")
    ax.set_title("Random Forest: walidacja krzyżowa konfiguracji")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, path)


# ---------- Macierze pomyłek i porównanie modeli ----------


def plot_confusion_pair(cms: dict[str, pd.DataFrame], path: Path, title: str = "") -> None:
    """Znormalizowane wierszami macierze pomyłek (recall na przekątnej), obok siebie."""
    n = len(cms)
    ncols = min(n, 2)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.2 * nrows), squeeze=False)
    for ax, (name, cm) in zip(axes.flat, cms.items()):
        sns.heatmap(100 * cm, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100,
                    cbar=False, ax=ax, square=True, annot_kws={"size": 9})
        ax.set_title(name)
        ax.set_xlabel("klasa przewidziana")
        ax.set_ylabel("klasa rzeczywista")
    for ax in axes.flat[n:]:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    _save(fig, path)


def plot_per_class_comparison(per_class: pd.DataFrame, path: Path) -> None:
    """per_class: kolumny [model, class, precision, recall, f1]."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, metric in zip(axes, ["precision", "recall", "f1"]):
        sns.barplot(data=per_class, x="class", y=metric, hue="model", order=CLASS_ORDER,
                    ax=ax, palette="tab10")
        ax.set_title(metric)
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        if ax is not axes[-1]:
            ax.get_legend().remove()
    axes[-1].legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    _save(fig, path)


def plot_overall_comparison(summary: pd.DataFrame, path: Path) -> None:
    metrics = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    df = summary.set_index("model")[metrics].T
    ax = df.plot(kind="bar", figsize=(9, 4), rot=0, width=0.8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=7, rotation=90, padding=2)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("wartość")
    ax.set_title("Porównanie modeli na zbiorze testowym")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    _save(ax.get_figure(), path)


# ---------- Analiza błędów ----------


def plot_recall_vs_time(tables: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, len(tables), figsize=(6.5 * len(tables), 4), sharey=True,
                             squeeze=False)
    for ax, (name, t) in zip(axes.flat, tables.items()):
        for cls in t.columns:
            ax.plot(t.index, t[cls], marker=".", label=cls, color=CLASS_PALETTE[cls])
        ax.set_title(name)
        ax.set_xlabel("czas od wprowadzenia awarii [h]")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("odsetek poprawnych predykcji (recall)")
    axes[0, -1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Skuteczność rozpoznawania w funkcji czasu od wystąpienia awarii")
    _save(fig, path)


def plot_per_run_accuracy(per_run: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=per_run, x="class", y="accuracy", hue="model", order=CLASS_ORDER,
                ax=ax, palette=MODEL_COLORS, fliersize=2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("")
    ax.set_ylabel("odsetek poprawnych predykcji w symulacji")
    ax.set_title("Rozrzut skuteczności między symulacjami testowymi (po 30 na klasę)")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def plot_agreement(agreement: dict[str, pd.DataFrame] | pd.DataFrame, path: Path) -> None:
    ax = agreement.plot(kind="bar", stacked=True, figsize=(8, 4), rot=0,
                        color=["tab:green", "tab:blue", "tab:orange", "tab:red"])
    ax.set_ylabel("% próbek klasy")
    ax.set_xlabel("")
    ax.set_title("Zgodność predykcji kNN i Random Forest")
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    _save(ax.get_figure(), path)


def plot_confidence(conf: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, len(conf), figsize=(6 * len(conf), 3.8), squeeze=False)
    for ax, (name, df) in zip(axes.flat, conf.items()):
        bins = np.linspace(0, 1, 21)
        ax.hist(df.loc[df["correct"], "confidence"], bins=bins, alpha=0.6, density=True,
                label="poprawne")
        ax.hist(df.loc[~df["correct"], "confidence"], bins=bins, alpha=0.6, density=True,
                label="błędne")
        ax.set_title(name)
        ax.set_xlabel("maksymalne prawdopodobieństwo klasy")
        ax.set_ylabel("gęstość")
        ax.legend()
    fig.suptitle("Pewność predykcji dla poprawnych i błędnych klasyfikacji")
    _save(fig, path)


def plot_prediction_timelines(test: pd.DataFrame, preds: dict[str, np.ndarray], runs: dict,
                              path: Path) -> None:
    """Przewidziana klasa w czasie dla przykładowej symulacji każdej klasy."""
    ypos = {c: i for i, c in enumerate(CLASSES)}
    fig, axes = plt.subplots(len(runs), 1, figsize=(11, 1.6 * len(runs)), sharex=True)
    onset_h = FAULT_ONSET["testing"] * SAMPLE_MINUTES / 60
    for ax, (cls, run_id) in zip(axes, runs.items()):
        mask = (test["runId"] == run_id).to_numpy()
        hours = test.loc[mask, "sample"].to_numpy() * SAMPLE_MINUTES / 60
        for offset, (name, pred) in zip([-0.15, 0.15], preds.items()):
            y = np.vectorize(ypos.get)(pred[mask]) + offset
            ax.scatter(hours, y, s=2, color=MODEL_COLORS[name], label=name)
        ax.axhline(ypos[cls], color="gray", lw=0.6, ls=":")
        if cls != 0:
            ax.axvline(onset_h, color="red", lw=1, ls="--")
        ax.set_yticks(range(len(CLASSES)), CLASS_ORDER, fontsize=7)
        ax.set_ylabel(f"{CLASS_LABELS[cls]}\nrun {run_id % 10_000}", fontsize=8)
    axes[0].legend(markerscale=5, fontsize=8, loc="upper left", ncol=2)
    axes[-1].set_xlabel("czas symulacji [h]  (czerwona linia: wprowadzenie awarii, próbka 160)")
    fig.suptitle("Przewidywana klasa w czasie – przykładowe symulacje testowe")
    _save(fig, path)


def plot_smoothing(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, grp in table.groupby("model"):
        ax.plot(grp["window"] * SAMPLE_MINUTES, grp["f1_macro"], marker="o", label=name,
                color=MODEL_COLORS.get(name))
    ax.set_xlabel("długość okna głosowania [min]")
    ax.set_ylabel("F1 (macro) – test")
    ax.set_title("Wpływ przyczynowego głosowania większościowego w czasie")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path)


# ---------- Ważność zmiennych (RF) ----------


def plot_feature_importance(imp: pd.DataFrame, path: Path, top: int = 20) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.3 * top + 1.5))
    a = imp.sort_values("impurity", ascending=False).head(top)[::-1]
    axes[0].barh(a.index, a["impurity"], color=MODEL_COLORS["RF"])
    axes[0].set_title("Mean decrease in impurity")
    b = imp.sort_values("permutation_mean", ascending=False).head(top)[::-1]
    axes[1].barh(b.index, b["permutation_mean"], xerr=b["permutation_std"], color="tab:olive")
    axes[1].set_title("Permutation importance (spadek F1 macro, test)")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"Random Forest – {top} najważniejszych zmiennych")
    _save(fig, path)


def plot_knn_feature_subsets(table: pd.DataFrame, rf_f1: float, path: Path) -> None:
    f1_cols = [c for c in table.columns if c.startswith("f1_") and c != "f1_macro"
               and c != "f1_weighted"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(table["n_features"], table["f1_macro"], marker="o", color=MODEL_COLORS["kNN"],
                 label="kNN (top-k zmiennych)")
    axes[0].axhline(rf_f1, color=MODEL_COLORS["RF"], ls="--", label="RF (wszystkie zmienne)")
    axes[0].set_xlabel("liczba zmiennych (ranking ważności RF, train)")
    axes[0].set_ylabel("F1 (macro) – test")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    for c in f1_cols:
        cls = c.removeprefix("f1_")
        axes[1].plot(table["n_features"], table[c], marker=".", label=cls,
                     color=CLASS_PALETTE.get(cls))
    axes[1].set_xlabel("liczba zmiennych")
    axes[1].set_ylabel("F1 klasy – test")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.suptitle("kNN na podzbiorach zmiennych – wpływ nieistotnych wymiarów na odległości")
    _save(fig, path)


# ---------- Wpływ PCA ----------


def plot_pca_impact(sweep: pd.DataFrame, cumvar: np.ndarray, thresholds: dict, path: Path,
                    n_features: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for name, grp in sweep.groupby("model"):
        grp = grp.sort_values("n_components")
        c = MODEL_COLORS.get(name)
        axes[0].plot(grp["n_components"], grp["f1_macro"], marker="o", label=name, color=c)
        axes[1].plot(grp["n_components"], grp["accuracy"], marker="o", label=name, color=c)
        axes[2].plot(grp["n_components"], grp["fit_time_s"] + grp["predict_time_s"],
                     marker="o", label=name, color=c)
    for ax in axes[:2]:
        ax2 = ax.twinx()
        ax2.plot(np.arange(1, len(cumvar) + 1), cumvar, color="gray", alpha=0.4, lw=1)
        ax2.set_ylim(0, 1.02)
        ax2.set_ylabel("skumulowana wariancja", color="gray")
    for ax in axes:
        for thr, n in thresholds.items():
            ax.axvline(n, color="gray", ls="--", lw=0.8)
            ax.text(n, ax.get_ylim()[1], f"{int(thr * 100)}%", fontsize=7, ha="center",
                    va="bottom", color="gray")
        ax.set_xlabel("liczba składowych PCA")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("F1 (macro) – test")
    axes[1].set_ylabel("accuracy – test")
    axes[2].set_ylabel("czas uczenia + predykcji [s]")
    axes[2].set_yscale("log")
    axes[0].legend()
    fig.suptitle(f"Wpływ liczby składowych PCA na klasyfikację ({n_features} = wszystkie zmienne)",
                 y=1.04)
    _save(fig, path)


def plot_pca_per_class(sweep_pc: pd.DataFrame, path: Path) -> None:
    """Heatmapa F1 dla klas w funkcji liczby składowych, osobno dla modeli."""
    models = sweep_pc["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 3.6), squeeze=False)
    for ax, name in zip(axes.flat, models):
        t = sweep_pc[sweep_pc["model"] == name].pivot(index="class", columns="n_components",
                                                      values="f1")
        t = t.reindex(CLASS_ORDER)
        sns.heatmap(t, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1, ax=ax,
                    cbar=False, annot_kws={"size": 7})
        ax.set_title(f"{name}: F1 klas vs liczba składowych PCA")
        ax.set_xlabel("liczba składowych")
        ax.set_ylabel("")
    _save(fig, path)


def plot_decision_regions_2d(models: dict, Z_train, y_train, Z_test, y_test, path: Path,
                             n_points: int = 3000, seed: int = 42) -> None:
    """Granice decyzyjne w przestrzeni PC1-PC2 (modele uczone tylko na 2 składowych)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z_test), size=min(n_points, len(Z_test)), replace=False)
    lo = np.percentile(Z_test, 0.5, axis=0)
    hi = np.percentile(Z_test, 99.5, axis=0)
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    ypos = {c: i for i, c in enumerate(CLASSES)}
    cmap = matplotlib.colors.ListedColormap([CLASS_PALETTE[c] for c in CLASS_ORDER])

    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 5.5), squeeze=False)
    for ax, (name, model) in zip(axes.flat, models.items()):
        zz = np.vectorize(ypos.get)(model.predict(grid)).reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=np.arange(len(CLASSES) + 1) - 0.5, cmap=cmap, alpha=0.25)
        ax.scatter(Z_test[idx, 0], Z_test[idx, 1], c=np.vectorize(ypos.get)(y_test[idx]),
                   cmap=cmap, vmin=-0.5, vmax=len(CLASSES) - 0.5, s=4, alpha=0.7)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"{name} uczony na PC1–PC2")
    handles = [plt.Line2D([], [], marker="o", ls="", color=CLASS_PALETTE[c], label=c)
               for c in CLASS_ORDER]
    axes[0, -1].legend(handles=handles, fontsize=8, loc="upper right")
    fig.suptitle("Obszary decyzyjne w przestrzeni PC1–PC2 (punkty: losowe próbki testowe)")
    _save(fig, path)
