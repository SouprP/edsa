from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.utils.data_loader import (
    get_feature_cols,
    load_tep,
)

# ============================================================
# Configuration
# ============================================================

DATA_DIR = "data"
CACHE_DIR = "cache"
OUTPUT_DIR = Path("results/preprocessing_comparison")

FAULTS = [4, 6, 8, 13, 15]
N_RUNS = 30
SEED = 42

# Przykładowe zmienne procesowe.
# Możesz zmienić je na dowolne kolumny xmeas_* lub xmv_*.
FEATURES = [
    "xmeas_1",
    "xmeas_2",
    "xmeas_7",
    "xmeas_10",
    "xmv_1",
    "xmv_7",
]

# Histogramy
N_BINS = 50

# Czy zapisywać wykresy osobno dla każdej zmiennej?
SAVE_INDIVIDUAL = True


# ============================================================
# Data loading
# ============================================================


def load_data():
    train, test = load_tep(
        data_dir=DATA_DIR,
        faults=FAULTS,
        n_runs=N_RUNS,
        seed=SEED,
        cache_dir=CACHE_DIR,
    )

    print("Training:", train.shape)
    print("Testing:", test.shape)

    return train, test


# ============================================================
# Preprocessing
# ============================================================


def prepare_data(train_df, test_df):
    feature_cols = get_feature_cols(train_df)

    metadata_cols = ["faultNumber", "simulationRun", "sample"]

    train_metadata = train_df[metadata_cols].copy()
    test_metadata = test_df[metadata_cols].copy()

    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    minmax_scaler = MinMaxScaler()
    standard_scaler = StandardScaler()

    X_train_norm = minmax_scaler.fit_transform(X_train)
    X_test_norm = minmax_scaler.transform(X_test)

    X_train_std = standard_scaler.fit_transform(X_train)
    X_test_std = standard_scaler.transform(X_test)

    raw_train = pd.concat([train_metadata, X_train], axis=1)
    raw_test = pd.concat([test_metadata, X_test], axis=1)

    normalized_train = pd.concat(
        [
            train_metadata,
            pd.DataFrame(X_train_norm, columns=feature_cols, index=X_train.index),
        ],
        axis=1,
    )

    normalized_test = pd.concat(
        [
            test_metadata,
            pd.DataFrame(X_test_norm, columns=feature_cols, index=X_test.index),
        ],
        axis=1,
    )

    standardized_train = pd.concat(
        [
            train_metadata,
            pd.DataFrame(X_train_std, columns=feature_cols, index=X_train.index),
        ],
        axis=1,
    )

    standardized_test = pd.concat(
        [
            test_metadata,
            pd.DataFrame(X_test_std, columns=feature_cols, index=X_test.index),
        ],
        axis=1,
    )

    return {
        "raw": (raw_train, raw_test),
        "normalized": (normalized_train, normalized_test),
        "standardized": (standardized_train, standardized_test),
    }


# ============================================================
# Plotting
# ============================================================


def plot_time_series(data, feature, fault_number, simulation_run):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    transformations = [
        ("raw", "Raw data"),
        ("normalized", "Min-Max normalization"),
        ("standardized", "Standardization"),
    ]

    for ax, (key, title) in zip(axes, transformations):
        train_df, _ = data[key]

        selected = train_df[
            (train_df["faultNumber"] == fault_number)
            & (train_df["simulationRun"] == simulation_run)
        ].sort_values("sample")

        ax.plot(selected["sample"], selected[feature], linewidth=1)

        ax.set_title(title)
        ax.set_ylabel(feature)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Sample")

    fig.suptitle(
        f"{feature} | Fault {fault_number} | Run {simulation_run}", fontsize=14
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / (
        f"timeseries_{feature}_fault{fault_number}_run{simulation_run}.png"
    )

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_comparison(
    datasets: dict,
    feature: str,
    output_dir: Path,
):
    """
    Tworzy histogramy jednej zmiennej:
    raw, normalized, standardized.

    Porównuje rozkłady treningowe i testowe.
    """

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
    )

    titles = [
        "Before preprocessing",
        "MinMax normalization",
        "Standardization",
    ]

    keys = [
        "raw",
        "normalized",
        "standardized",
    ]

    for ax, title, key in zip(axes, titles, keys):
        train_data, test_data = datasets[key]

        ax.hist(
            train_data[feature].dropna(),
            bins=N_BINS,
            alpha=0.6,
            density=True,
            label="Training",
        )

        ax.hist(
            test_data[feature].dropna(),
            bins=N_BINS,
            alpha=0.6,
            density=True,
            label="Testing",
        )

        ax.set_title(title)
        ax.set_xlabel(feature)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"Preprocessing comparison: {feature}",
        fontsize=15,
    )

    plt.tight_layout()

    if SAVE_INDIVIDUAL:
        fig.savefig(
            output_dir / f"{feature}_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )

    plt.show()
    plt.close(fig)


def plot_all_features(
    datasets: dict,
    features: list[str],
    output_dir: Path,
):
    """
    Tworzy jeden zbiorczy wykres dla wszystkich zmiennych.
    Każdy wiersz odpowiada jednej zmiennej.
    """

    fig, axes = plt.subplots(
        len(features),
        3,
        figsize=(18, 4 * len(features)),
        squeeze=False,
    )

    titles = [
        "Before preprocessing",
        "MinMax normalization",
        "Standardization",
    ]

    keys = [
        "raw",
        "normalized",
        "standardized",
    ]

    for row, feature in enumerate(features):
        for col, (key, title) in enumerate(zip(keys, titles)):
            ax = axes[row, col]

            train_data, test_data = datasets[key]

            ax.hist(
                train_data[feature].dropna(),
                bins=N_BINS,
                alpha=0.6,
                density=True,
                label="Training",
            )

            ax.hist(
                test_data[feature].dropna(),
                bins=N_BINS,
                alpha=0.6,
                density=True,
                label="Testing",
            )

            ax.set_title(f"{feature} - {title}")
            ax.set_xlabel("Value")
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "all_features_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)


# ============================================================
# Main
# ============================================================


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Load data
    train, test = load_data()

    # 2. Check features
    available_features = get_feature_cols(train)

    features = [feature for feature in FEATURES if feature in available_features]

    if not features:
        raise ValueError("Żadna z wybranych zmiennych nie istnieje w danych.")

    print("\nSelected features:")
    print(features)

    # 3. Preprocessing
    datasets = prepare_data(
        train,
        test,
    )

    # 4. Individual plots
    #    for feature in features:
    #       plot_feature_comparison(
    #            datasets,
    #            feature,
    #            OUTPUT_DIR,
    #        )

    #    # 5. Combined plot
    #    plot_all_features(
    #        datasets,
    #        features,
    #        OUTPUT_DIR,
    #    )

    for feature in features:
        plot_time_series(datasets, feature=feature, fault_number=4, simulation_run=41)

    print("\nPlots saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
