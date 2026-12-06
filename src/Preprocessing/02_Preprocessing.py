from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.utils.data_loader import (
    RUN_ID_COL,
    SAMPLES_PER_RUN,
    get_feature_cols,
    load_tep,
)


def print_selected_runs(train, test):
    faults = sorted(train["faultNumber"].unique())

    for fault in faults:
        train_runs = np.sort(
            train.loc[train["faultNumber"] == fault, "simulationRun"].unique()
        )

        test_runs = np.sort(
            test.loc[test["faultNumber"] == fault, "simulationRun"].unique()
        )

        print(f"\nFault {fault}")
        print(f"  Training: {train_runs.tolist()}")
        print(f"  Testing:  {test_runs.tolist()}")
        print(f"  Liczba:   train={len(train_runs)}, test={len(test_runs)}")
        print(f"  Te same:  {np.array_equal(train_runs, test_runs)}")


# ---------- 1. Jakość danych ----------


def check_run_integrity(df: pd.DataFrame, expected_len: int) -> dict:
    sizes = df.groupby(RUN_ID_COL).size()
    diffs = (
        df.sort_values([RUN_ID_COL, "sample"])
        .groupby(RUN_ID_COL)["sample"]
        .diff()
        .dropna()
    )
    return {
        "n_runs": int(sizes.size),
        "runs_with_wrong_length": int((sizes != expected_len).sum()),
        "time_gaps": int((diffs != 1).sum()),
    }


def data_quality_report(
    df: pd.DataFrame, feature_cols: list[str], expected_len: int
) -> tuple[dict, pd.DataFrame]:
    X = df[feature_cols]
    missing = X.isna().sum()
    unique = X.nunique(dropna=True)

    per_variable = pd.DataFrame(
        {
            "missing": missing,
            "missing_%": 100 * missing / len(X),
            "inf": np.isinf(X.to_numpy(dtype=float)).sum(axis=0),
            "unique": unique,
            "std": X.std(),
            "constant": unique <= 1,
        }
    )

    summary = {
        "rows": len(df),
        "features": len(feature_cols),
        "missing_total": int(missing.sum()),
        "missing_%": float(100 * missing.sum() / X.size),
        "inf_total": int(per_variable["inf"].sum()),
        "duplicated_rows": int(X.duplicated().sum()),
        "constant_features": int(per_variable["constant"].sum()),
        **check_run_integrity(df, expected_len),
    }
    return summary, per_variable


# ---------- 2. Braki danych ----------


class MissingValueHandler:
    def fit(self, train: pd.DataFrame, cols: list[str]):
        self.cols = list(cols)
        self.fill_values = train[cols].replace([np.inf, -np.inf], np.nan).median()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.cols].replace([np.inf, -np.inf], np.nan)

        if not X.isna().any().any():
            return df.copy()

        out = df.copy()
        X = pd.concat([df[[RUN_ID_COL, "sample"]], X], axis=1).sort_values(
            [RUN_ID_COL, "sample"]
        )

        X[self.cols] = X.groupby(RUN_ID_COL)[self.cols].ffill()
        X[self.cols] = X[self.cols].fillna(self.fill_values)
        out[self.cols] = X[self.cols].reindex(out.index)

        return out


# ---------- 3. Zmienne stałe ----------


class ConstantFeatureRemover:
    def __init__(self, tol: float = 1e-12):
        self.tol = tol

    def fit(self, train: pd.DataFrame, cols: list[str]):
        std = train[cols].std().fillna(0.0)
        self.dropped = [c for c in cols if std[c] <= self.tol]
        self.kept = [c for c in cols if c not in self.dropped]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=self.dropped)


# ---------- 4. Wartości odstające ----------


class OutlierDetector:
    def __init__(self, method="iqr", k=1.5, z=3.0):
        if method not in {"iqr", "zscore"}:
            raise ValueError("method musi być 'iqr' lub 'zscore'")
        self.method = method
        self.k = k
        self.z = z

    def fit(self, reference: pd.DataFrame, cols: list[str]):
        X = reference[cols].astype(float)

        if self.method == "iqr":
            q1 = X.quantile(0.25)
            q3 = X.quantile(0.75)
            iqr = q3 - q1
            self.lower = q1 - self.k * iqr
            self.upper = q3 + self.k * iqr
        else:
            mean = X.mean()
            std = X.std()
            self.lower = mean - self.z * std
            self.upper = mean + self.z * std

        self.cols = list(cols)
        return self

    def flag(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.cols].astype(float)
        return (X < self.lower) | (X > self.upper)

    def report(self, df: pd.DataFrame) -> pd.DataFrame:
        return 100 * self.flag(df).groupby(df["faultNumber"].to_numpy()).mean().T


# ---------- 5. Skalowanie ----------


def fit_scalers(
    train: pd.DataFrame,
    cols: list[str],
    normal_only: bool = False,
) -> dict:
    X = train.loc[train["faultNumber"].eq(0), cols] if normal_only else train[cols]

    X = X.to_numpy(dtype=float)

    return {
        "standard": StandardScaler().fit(X),
        "minmax": MinMaxScaler().fit(X),
    }


def apply_scaler(
    df: pd.DataFrame,
    scaler,
    cols: list[str],
) -> pd.DataFrame:
    scaled = pd.DataFrame(
        scaler.transform(df[cols].to_numpy(dtype=float)),
        columns=cols,
        index=df.index,
    )

    other = [c for c in df.columns if c not in cols]
    return pd.concat([df[other], scaled], axis=1)[df.columns]


# ---------- 6. Wpływ skalowania ----------


def distribution_summary(
    variants: dict[str, pd.DataFrame],
    cols: list[str],
) -> pd.DataFrame:
    rows = {}

    for name, df in variants.items():
        X = df[cols]

        rows[name] = {
            "mean_min": X.mean().min(),
            "mean_max": X.mean().max(),
            "std_min": X.std().min(),
            "std_max": X.std().max(),
            "min": X.min().min(),
            "max": X.max().max(),
            "mean_abs_skew": float(np.abs(stats.skew(X, axis=0)).mean()),
            "mean_kurtosis": float(stats.kurtosis(X, axis=0).mean()),
        }

    return pd.DataFrame(rows).T


def stratified_sample(
    df: pd.DataFrame,
    n_per_class: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    indices = [
        rng.choice(
            ix,
            size=min(n_per_class, len(ix)),
            replace=False,
        )
        for ix in df.groupby("faultNumber").indices.values()
    ]

    return df.iloc[np.sort(np.concatenate(indices))]


def knn_indices(X: np.ndarray, k: int) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    return nn.kneighbors(X, return_distance=False)[:, 1:]


def distance_impact(
    raw: pd.DataFrame,
    standard: pd.DataFrame,
    minmax: pd.DataFrame,
    cols: list[str],
    n_per_class: int = 300,
    k: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    sample = stratified_sample(raw, n_per_class, seed)

    matrices = {
        "raw": raw.loc[sample.index, cols].to_numpy(float),
        "standard": standard.loc[sample.index, cols].to_numpy(float),
        "minmax": minmax.loc[sample.index, cols].to_numpy(float),
    }

    raw_dist = pdist(matrices["raw"])
    raw_knn = knn_indices(matrices["raw"], k)

    results = []

    for name, X in matrices.items():
        dist = raw_dist if name == "raw" else pdist(X)
        knn = raw_knn if name == "raw" else knn_indices(X, k)

        variance = X.var(axis=0)
        variance_share = np.sort(variance / variance.sum())[::-1]

        overlap = np.mean([len(set(a) & set(b)) / k for a, b in zip(raw_knn, knn)])

        results.append(
            {
                "variant": name,
                "mean_distance": dist.mean(),
                "cv_distance": dist.std() / dist.mean(),
                "spearman_vs_raw": (
                    1.0 if name == "raw" else stats.spearmanr(raw_dist, dist)[0]
                ),
                "knn_overlap_vs_raw": overlap,
                "top3_variance_share": variance_share[:3].sum(),
            }
        )

    return pd.DataFrame(results).set_index("variant")


def test_transfer_check(
    test_std: pd.DataFrame,
    test_mm: pd.DataFrame,
    cols: list[str],
) -> dict:
    std = test_std[cols]
    mm = test_mm[cols].to_numpy()

    return {
        "test_std_mean_abs_max": float(std.mean().abs().max()),
        "test_std_min": float(std.std().min()),
        "test_std_max": float(std.std().max()),
        "minmax_outside_0_1_%": float(100 * ((mm < 0) | (mm > 1)).mean()),
    }


# ---------- 7. Wykresy ----------


def plot_scale_comparison(raw, standard, minmax, cols, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, (title, df) in zip(
        axes,
        [
            ("Surowe", raw),
            ("Standaryzacja", standard),
            ("Min-max", minmax),
        ],
    ):
        ax.boxplot(
            [df[c].to_numpy() for c in cols],
            showfliers=False,
        )
        ax.set_title(title)
        ax.set_xlabel("zmienna")

        ticks = list(range(1, len(cols) + 1, 5))
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticks)

    axes[0].set_yscale("symlog")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distribution_before_after(raw, standard, minmax, variables, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(variables),
        3,
        figsize=(11, 2.5 * len(variables)),
        squeeze=False,
    )

    for i, variable in enumerate(variables):
        for j, (title, df) in enumerate(
            [
                ("surowe", raw),
                ("standaryzacja", standard),
                ("min-max", minmax),
            ]
        ):
            axes[i, j].hist(
                df.loc[df["faultNumber"].eq(0), variable],
                bins=50,
            )
            axes[i, j].set_title(f"{variable} - {title}")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distance_impact(
    distance_table: pd.DataFrame,
    path,
):
    import matplotlib.pyplot as plt

    ax = distance_table[["spearman_vs_raw", "knn_overlap_vs_raw"]].plot(
        kind="bar", figsize=(8, 4)
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("wartość")
    ax.set_title("Wpływ skalowania na podobieństwo obserwacji")
    ax.legend()
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cols: list[str],
) -> pd.DataFrame:
    """
    Porównuje zakresy i podstawowe statystyki cech
    w zbiorze treningowym i testowym.
    """

    rows = []

    for col in cols:
        tr = train[col].replace([np.inf, -np.inf], np.nan).dropna()
        te = test[col].replace([np.inf, -np.inf], np.nan).dropna()

        q01 = tr.quantile(0.01)
        q99 = tr.quantile(0.99)
        iqr = tr.quantile(0.75) - tr.quantile(0.25)

        rows.append(
            {
                "feature": col,
                "train_min": tr.min(),
                "train_max": tr.max(),
                "test_min": te.min(),
                "test_max": te.max(),
                "train_median": tr.median(),
                "test_median": te.median(),
                "train_std": tr.std(),
                "test_std": te.std(),
                # Odsetek testowych wartości poza zakresem
                # 1-99 percentyl treningu
                "test_outside_train_1_99_%": 100 * ((te < q01) | (te > q99)).mean(),
                # Różnica median w jednostkach IQR treningowego
                "median_shift_iqr": (
                    abs(te.median() - tr.median()) / iqr if iqr > 0 else np.nan
                ),
            }
        )

    return pd.DataFrame(rows).set_index("feature")


# ---------- 8. Uruchomienie etapu 2 ----------

if __name__ == "__main__":
    DATA_DIR = Path(".")
    OUT_DIR = Path("results/stage2")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 5 awarii + stan normalny = 6 klas.
    FAULTS = [4, 6, 8, 13, 15]

    train, test = load_tep(
        DATA_DIR,
        FAULTS,
        n_runs=30,
        seed=42,
        cache_dir="cache",
    )

    # 1. Jakość danych
    feature_cols = get_feature_cols(train)
    print(f"Liczba zmiennych: {len(feature_cols)}")

    # Kontrola jakości train i test
    for name, df, split in [
        ("train", train, "training"),
        ("test", test, "testing"),
    ]:
        summary, per_variable = data_quality_report(
            df,
            feature_cols,
            SAMPLES_PER_RUN[split],
        )

        print(f"\n--- Jakość danych: {name} ---")
        print(summary)

    # Porównanie train i test
    comparison = compare_train_test(
        train,
        test,
        feature_cols,
    )

    comparison.to_csv(OUT_DIR / "train_test_comparison.csv")

    print("\n--- Porównanie train/test ---")
    print(comparison.round(3))

    for name, df, split in [
        ("train", train, "training"),
        ("test", test, "testing"),
    ]:
        summary, per_variable = data_quality_report(
            df,
            feature_cols,
            SAMPLES_PER_RUN[split],
        )

        print(f"\n--- Jakość danych: {name} ---")
        print(summary)

        per_variable.to_csv(OUT_DIR / f"quality_{name}_per_variable.csv")

    # 2. Braki danych
    missing = MissingValueHandler().fit(
        train,
        feature_cols,
    )

    train_clean = missing.transform(train)
    test_clean = missing.transform(test)

    # 3. Zmienne stałe
    constants = ConstantFeatureRemover().fit(
        train_clean,
        feature_cols,
    )

    train_clean = constants.transform(train_clean)
    test_clean = constants.transform(test_clean)

    feature_cols = constants.kept

    print(
        "\nUsunięte zmienne stałe:",
        constants.dropped or "brak",
    )
    print(
        "Liczba zmiennych po preprocessingu:",
        len(feature_cols),
    )

    # 4. Wartości odstające
    normal_train = train_clean[train_clean["faultNumber"].eq(0)]

    outliers = OutlierDetector(
        method="iqr",
        k=1.5,
    ).fit(
        normal_train,
        feature_cols,
    )

    outlier_train = outliers.report(train_clean)
    outlier_test = outliers.report(test_clean)

    outlier_train.to_csv(OUT_DIR / "outliers_train.csv")
    outlier_test.to_csv(OUT_DIR / "outliers_test.csv")

    print("\n--- Odstające: train ---")
    print(outlier_train.round(2))

    # 5. Standaryzacja i normalizacja
    scalers = fit_scalers(
        train_clean,
        feature_cols,
        normal_only=False,
    )

    train_standard = apply_scaler(
        train_clean,
        scalers["standard"],
        feature_cols,
    )
    test_standard = apply_scaler(
        test_clean,
        scalers["standard"],
        feature_cols,
    )

    train_minmax = apply_scaler(
        train_clean,
        scalers["minmax"],
        feature_cols,
    )
    test_minmax = apply_scaler(
        test_clean,
        scalers["minmax"],
        feature_cols,
    )

    # 6. Wpływ skalowania
    distribution = distribution_summary(
        {
            "raw": train_clean,
            "standard": train_standard,
            "minmax": train_minmax,
        },
        feature_cols,
    )

    distance = distance_impact(
        train_clean,
        train_standard,
        train_minmax,
        feature_cols,
    )

    transfer = test_transfer_check(
        test_standard,
        test_minmax,
        feature_cols,
    )

    distribution.to_csv(OUT_DIR / "distribution_summary.csv")
    distance.to_csv(OUT_DIR / "distance_impact.csv")

    print("\n--- Porównanie skalowania ---")
    print(distribution.round(4))

    print("\n--- Wpływ skalowania na odległości ---")
    print(distance.round(4))

    print("\n--- Przeniesienie parametrów train -> test ---")
    print(transfer)

    # 7. Wykresy
    selected = [
        x
        for x in [
            "xmeas_7",
            "xmeas_9",
            "xmeas_21",
            "xmv_10",
        ]
        if x in feature_cols
    ]

    plot_scale_comparison(
        train_clean,
        train_standard,
        train_minmax,
        feature_cols,
        OUT_DIR / "scale_comparison.png",
    )

    if selected:
        plot_distribution_before_after(
            train_clean,
            train_standard,
            train_minmax,
            selected,
            OUT_DIR / "distribution_before_after.png",
        )

    plot_distance_impact(
        distance,
        OUT_DIR / "distance_impact.png",
    )

    print("\nEtap 2 zakończony.")
    print(f"Wyniki zapisano w: {OUT_DIR}")
