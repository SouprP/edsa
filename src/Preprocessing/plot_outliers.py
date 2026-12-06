from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ============================================================
# Configuration
# ============================================================

INPUT_CSV = Path("results/stage2/outliers_train.csv")
OUTPUT_DIR = Path("results/outliers/plots")

FAULTS = [0, 4, 6, 8, 13, 15]


# ============================================================
# Load data
# ============================================================


def load_report(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    report = pd.read_csv(path, index_col=0)

    # Ensure fault columns are consistently represented
    report.columns = report.columns.astype(str)

    expected_columns = [str(fault) for fault in FAULTS]
    missing = set(expected_columns) - set(report.columns)

    if missing:
        raise ValueError(f"Missing fault columns in CSV: {missing}")

    report = report[expected_columns]
    report = report.apply(pd.to_numeric, errors="raise")

    return report


# ============================================================
# Plot 1: Outlier percentage heatmap
# ============================================================


def plot_outlier_heatmap(report: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 16))

    sns.heatmap(
        report,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Wartości odstające [%]"},
        ax=ax,
    )

    ax.set_title("Procent wartości odstających dla każdej cechy i klasy awarii")
    ax.set_xlabel("Klasa awarii")
    ax.set_ylabel("Zmienna")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "outlier_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Plot 2: Mean outlier percentage per fault class
# ============================================================


def plot_mean_outliers(report: pd.DataFrame):
    mean_outliers = report.mean(axis=0)

    fig, ax = plt.subplots(figsize=(9, 5))

    mean_outliers.plot(kind="bar", ax=ax)

    ax.set_title("Mean percentage of outliers per fault class")
    ax.set_xlabel("Fault class")
    ax.set_ylabel("Mean outlier percentage [%]")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "mean_outliers_per_class.png", dpi=200, bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# Main
# ============================================================


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = load_report(INPUT_CSV)

    plot_outlier_heatmap(report)
    plot_mean_outliers(report)

    print(f"Plots saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
