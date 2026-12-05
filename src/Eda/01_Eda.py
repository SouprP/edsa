import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kurtosis, skew

# ensure project root is importable when running `python src/eda.py` directly
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.data_loader import (
    FAULT_NAMES,
    META_COLS,
    RUN_ID_COL,
    get_feature_columns,
    load_tep,
)

# pandas display options to show full tables (all 52 variables) in terminal without truncation
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

# plot style configuration
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 10

# project paths
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "cache"
OUTPUT_DIR = BASE_DIR / "wyniki_etap1_eda"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# For 'training' returns exactly 90 000 rows (6 classes * 30 sims * 500 samples).
# For 'testing' returns exactly 172 800 rows (6 classes * 30 sims * 960 samples).


# xmeas_1   - przepływ substratu A
# xmeas_7   - ciśnienie w reaktorze
# xmeas_9   - 
# xmv_3     - zawór substratu A?
# xmv_10    - zawór chłodzenia


def main():
    # ==========================================================================
    # 1. DATA LOADING AND DATASET OVERVIEW (Sections 2.4 and 4.1)
    # ==========================================================================
    # in testing dataset, faults are introduced at sample = 160 (8h mark)
    FAULT_START_SAMPLE = 160
    FAULTS_LIST = [4, 6, 8, 13, 15]
    ALL_CLASSES = [0] + FAULTS_LIST

    df_train, df_test = load_tep(
        data_dir=DATA_DIR,
        faults=FAULTS_LIST,
        n_runs=30,
        seed=42,
        cache_dir=CACHE_DIR,
    )
    all_features, xmeas_cols, xmv_cols = get_feature_columns(df_train)

    # 4 selected variables for detailed analysis (3 xmeas + 1 xmv)
    selected_vars = ["xmeas_1", "xmeas_7", "xmeas_9", "xmv_10"]
    var_labels = {
        "xmeas_1": "xmeas_1: Przepływ składnika A [kscmh]",
        "xmeas_7": "xmeas_7: Ciśnienie w reaktorze [kPa]",
        "xmeas_9": "xmeas_9: Temperatura w reaktorze [°C]",
        "xmv_10": "xmv_10: Zawór wody chłodzącej reaktor [%]",
    }

    print("\n" + "=" * 85)
    print("ETAP 1: EKSPLORACYJNA ANALIZA DANYCH (EDA) - INFORMACJE PODSTAWOWE")
    print("=" * 85)
    print(f"Liczba obserwacji w zbiorze TRENINGOWYM : {len(df_train):,} (6 klas x 30 symulacji x 500 próbek)")
    print(f"Liczba obserwacji w zbiorze TESTOWYM    : {len(df_test):,} (6 klas x 30 symulacji x 960 próbek)")
    print(f"ŁĄCZNA liczba obserwacji w projekcie    : {len(df_train) + len(df_test):,}")
    print(f"Liczba wszystkich kolumn                : {df_train.shape[1]}")
    meta_present = [c for c in META_COLS + [RUN_ID_COL] if c in df_train.columns]
    print(f"  - Kolumny pomocnicze (metadane) [{len(meta_present)}]   : {meta_present}")
    print(f"  - Zmienne mierzone (xmeas)     [41]   : {xmeas_cols[0]} ... {xmeas_cols[-1]}")
    print(f"  - Sygnały sterujące (xmv)      [11]   : {xmv_cols[0]} ... {xmv_cols[-1]}")
    print(f"\nTypy danych w zbiorze:\n{df_train.dtypes.value_counts().to_string()}")
    print(f"Braki danych (NaN) - Treningowy: {df_train.isna().sum().sum()}, Testowy: {df_test.isna().sum().sum()}")

    print("\nZestawienie klas i liczby wybranych symulacji:")
    summary_classes = []
    for c in ALL_CLASSES:
        n_runs_tr = df_train[df_train["faultNumber"] == c]["simulationRun"].nunique()
        n_rows_tr = len(df_train[df_train["faultNumber"] == c])
        n_rows_te = len(df_test[df_test["faultNumber"] == c])
        summary_classes.append({
            "Klasa (faultNumber)": c,
            "Opis stanu": FAULT_NAMES[c],
            "Liczba symulacji": n_runs_tr,
            "Wiersze (Train)": n_rows_tr,
            "Wiersze (Test)": n_rows_te,
        })
    print(pd.DataFrame(summary_classes).to_string(index=False))

    # ==========================================================================
    # 2. DESCRIPTIVE STATISTICS FOR ALL 52 VARIABLES (NORMAL STATE - Grade 3.0)
    # ==========================================================================
    df_norm_train = df_train[df_train["faultNumber"] == 0]

    print("\n" + "=" * 85)
    print("2. STATYSTYKI OPISOWE DLA WSZYSTKICH 52 ZMIENNYCH (STAN NORMALNY - FAULT 0)")
    print("=" * 85)

    stats_df = df_norm_train[all_features].describe().T
    stats_df = stats_df.rename(
        columns={
            "mean": "Średnia",
            "50%": "Mediana",
            "std": "Odch_std",
            "min": "Min",
            "max": "Max",
            "25%": "Q1 (25%)",
            "75%": "Q3 (75%)",
        }
    )
    # additional statistics: IQR, excess Kurtosis, and Skewness
    stats_df["IQR"] = stats_df["Q3 (75%)"] - stats_df["Q1 (25%)"]
    stats_df["Kurtoza"] = df_norm_train[all_features].apply(lambda x: kurtosis(x, fisher=True))
    stats_df["Skośność"] = df_norm_train[all_features].apply(lambda x: skew(x))

    cols_order = ["Średnia", "Mediana", "Odch_std", "Min", "Max", "Q1 (25%)", "Q3 (75%)", "IQR", "Kurtoza", "Skośność"]
    stats_df = stats_df[cols_order]

    print("Pełna tabela statystyk dla wszystkich 52 zmiennych (Stan Normalny):")
    print(stats_df.round(4).to_string())

    print("\nWyciąg statystyk dla 4 zmiennych wybranych do analizy szczegółowej:")
    print(stats_df.loc[selected_vars].round(4).to_string())

    # ==========================================================================
    # 3. CORRELATION MATRIX FOR ALL 52 VARIABLES
    # ==========================================================================
    print("\n" + "=" * 85)
    print("3. MACIERZ KORELACJI WSZYSTKICH 52 ZMIENNYCH (STAN NORMALNY)")
    print("=" * 85)
    corr_matrix = df_norm_train[all_features].corr()

    # extract top 10 most correlated variable pairs (upper triangle without diagonal)
    corr_unstacked = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)).unstack().dropna()
    top_corr = corr_unstacked.reindex(corr_unstacked.abs().sort_values(ascending=False).index).head(10)
    print("Top 10 najsilniej skorelowanych par zmiennych w stanie normalnym:")
    for (v1, v2), val in top_corr.items():
        print(f"  {v1:<10} <-> {v2:<10} : r = {val:+.4f}")

    plt.figure(figsize=(18, 15))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"label": "Współczynnik korelacji Pearsona (r)", "shrink": 0.8},
    )
    plt.title("Macierz korelacji Pearsona dla wszystkich 52 zmiennych procesowych (Stan Normalny)", fontsize=15, pad=12)
    plt.xticks(fontsize=7.5, rotation=90)
    plt.yticks(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "1_macierz_korelacji_52_zmienne.png", dpi=300)
    plt.close()

    # ==========================================================================
    # 4. VISUALIZATION OF 4 SELECTED VARIABLES - 3 PLOT TYPES 
    # ==========================================================================
    print("\nGenerowanie wykresów rozkładu dla 4 wybranych zmiennych (Histogram, Boxplot, Violin)...")
    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    fig.suptitle("Analiza szczegółowa 4 wybranych zmiennych w stanie normalnym (Fault 0)", fontsize=16, fontweight="bold")

    for i, var in enumerate(selected_vars):
        # plot type 1: Histogram with KDE
        sns.histplot(df_norm_train[var], kde=True, ax=axes[0, i], color="#1f77b4", bins=35)
        axes[0, i].set_title(f"Histogram + KDE\n{var_labels[var]}", fontweight="bold")
        axes[0, i].set_xlabel("")

        # plot type 2: Boxplot
        sns.boxplot(x=df_norm_train[var], ax=axes[1, i], color="#aec7e8", width=0.45)
        axes[1, i].set_title(f"Wykres pudełkowy (Boxplot): {var}")
        axes[1, i].set_xlabel("")

        # plot type 3 (additional): Violin plot with quartiles
        sns.violinplot(x=df_norm_train[var], ax=axes[2, i], color="#98df8a", inner="quartile")
        axes[2, i].set_title(f"Wykres skrzypcowy (Violin): {var}")
        axes[2, i].set_xlabel(var_labels[var])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUTPUT_DIR / "2_rozklady_4_zmienne_normalny.png", dpi=300)
    plt.close()

    # ==========================================================================
    # 5. TIME SERIES ANALYSIS AND FAULT COMPARISON
    # ==========================================================================
    print("\n" + "=" * 85)
    print("4. ANALIZA PRZEBIEGÓW CZASOWYCH I PORÓWNANIE Z 5 AWARIAMI (WYMAGANIA NA 4.0)")
    print("=" * 85)

    palette_faults = {
        0: "#2b2b2b",
        4: "#d62728",
        6: "#9467bd",
        8: "#ff7f0e",
        13: "#1f77b4",
        15: "#2ca02c",
    }

    fig, axes = plt.subplots(4, 2, figsize=(20, 14), sharex=True)
    fig.suptitle(
        "Przebiegi czasowe 4 wybranych zmiennych w zbiorze testowym (moment wprowadzenia awarii: sample = 160 / 8h)",
        fontsize=15,
        fontweight="bold",
    )

    left_group = [0, 4, 8, 15]
    right_group = [0, 6, 13]

    for i, var in enumerate(selected_vars):
        # left column: Fault 0, 4, 8, 15
        for f_num in left_group:
            first_run = int(df_test.loc[df_test["faultNumber"] == f_num, "simulationRun"].min())
            sub = df_test[(df_test["faultNumber"] == f_num) & (df_test["simulationRun"] == first_run)]
            lw = 1.6 if f_num == 0 else 1.2
            alpha = 0.95 if f_num == 0 else 0.8
            axes[i, 0].plot(sub["sample"], sub[var], label=FAULT_NAMES[f_num], color=palette_faults[f_num], lw=lw, alpha=alpha)

        axes[i, 0].axvline(FAULT_START_SAMPLE, color="black", linestyle="--", lw=1.8, label="Start awarii (sample=160)")
        axes[i, 0].set_ylabel(var_labels[var], fontweight="bold")
        if i == 0:
            axes[i, 0].set_title("Porównanie: Stan Normalny vs Fault 4 (Step), Fault 8 (Random), Fault 15 (Sticking)", fontweight="bold")
            axes[i, 0].legend(loc="upper left", fontsize=8.5, frameon=True)

        # right column: Fault 0, 6, 13
        for f_num in right_group:
            first_run = int(df_test.loc[df_test["faultNumber"] == f_num, "simulationRun"].min())
            sub = df_test[(df_test["faultNumber"] == f_num) & (df_test["simulationRun"] == first_run)]
            lw = 1.6 if f_num == 0 else 1.5
            axes[i, 1].plot(sub["sample"], sub[var], label=FAULT_NAMES[f_num], color=palette_faults[f_num], lw=lw, alpha=0.9)

        axes[i, 1].axvline(FAULT_START_SAMPLE, color="black", linestyle="--", lw=1.8, label="Start awarii (sample=160)")
        if i == 0:
            axes[i, 1].set_title("Porównanie: Stan Normalny vs Fault 6 (Utrata A - Step) i Fault 13 (Dryf kinetyki)", fontweight="bold")
            axes[i, 1].legend(loc="upper left", fontsize=8.5, frameon=True)

    axes[-1, 0].set_xlabel("Próbka czasowa (sample) [1 próbka = 3 min]")
    axes[-1, 1].set_xlabel("Próbka czasowa (sample) [1 próbka = 3 min]")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUTPUT_DIR / "3_przebiegi_czasowe_porownanie_awarii.png", dpi=300)
    plt.close()

    # compare distributions (Boxplots) after fault injection (sample > 160)
    df_test_post = df_test[df_test["sample"] > FAULT_START_SAMPLE]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle(
        "Porównanie rozkładów 4 wybranych zmiennych w stanie normalnym i podczas 5 awarii (po sample = 160)",
        fontsize=15,
        fontweight="bold",
    )

    for idx, var in enumerate(selected_vars):
        ax = axes[idx // 2, idx % 2]
        sns.boxplot(
            data=df_test_post,
            x="faultNumber",
            y=var,
            ax=ax,
            palette=[palette_faults[c] for c in ALL_CLASSES],
            showfliers=False,
            width=0.5,
        )
        ax.set_title(var_labels[var], fontweight="bold")
        ax.set_xlabel("Numer stanu / awarii (faultNumber)")
        ax.set_ylabel("Wartość zmiennej")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUTPUT_DIR / "4_porownanie_boxplot_6_klas.png", dpi=300)
    plt.close()

    # print summary comparison table in terminal
    comp_rows = []
    for var in selected_vars:
        for c in ALL_CLASSES:
            sub_var = df_test_post[df_test_post["faultNumber"] == c][var]
            comp_rows.append({
                "Zmienna": var,
                "Klasa": f"Fault {c}",
                "Średnia": sub_var.mean(),
                "Mediana": sub_var.median(),
                "Odch_std": sub_var.std(),
                "IQR": sub_var.quantile(0.75) - sub_var.quantile(0.25),
            })
    df_comp_stats = pd.DataFrame(comp_rows)
    print("Zestawienie średniej i odchylenia standardowego dla 4 wybranych zmiennych po sample = 160:")
    print(df_comp_stats.pivot(index="Klasa", columns="Zmienna", values=["Średnia", "Odch_std"]).round(3).to_string())

    # ==========================================================================
    # 6. ADDITIONAL QUANTITATIVE ANALYSIS (Grade 5.0)
    # ==========================================================================
    print("\n" + "=" * 85)
    print("5. DODATKOWA ANALIZA ILOŚCIOWA (WYMAGANIA NA 5.0)")
    print("=" * 85)

    # Part A: Identify variables that best differentiate normal state from specific faults
    # Metric 1: Cohen's d (standardized mean shift)
    # Metric 2: Variance Ratio / F-ratio (relative change in dispersion/oscillations)
    norm_sub = df_test_post[df_test_post["faultNumber"] == 0][all_features]
    norm_mean = norm_sub.mean()
    norm_std = norm_sub.std()
    norm_var = norm_sub.var()

    cohen_matrix = pd.DataFrame(index=all_features)
    var_ratio_matrix = pd.DataFrame(index=all_features)

    for f_num in FAULTS_LIST:
        f_sub = df_test_post[df_test_post["faultNumber"] == f_num][all_features]
        f_mean = f_sub.mean()
        f_std = f_sub.std()
        f_var = f_sub.var()

        pooled_std = np.sqrt((norm_std**2 + f_std**2) / 2.0)
        cohen_d = (f_mean - norm_mean).abs() / pooled_std
        v_ratio = f_var / norm_var

        cohen_matrix[f"Fault_{f_num}"] = cohen_d
        var_ratio_matrix[f"Fault_{f_num}"] = v_ratio

        print(f"\n--- AWARIA {f_num} ({FAULT_NAMES[f_num]}) vs STAN NORMALNY ---")
        top3_d = cohen_d.sort_values(ascending=False).head(4)
        top3_v = v_ratio.sort_values(ascending=False).head(4)
        print("  Top 4 zmienne różnicujące POZIOM (d Cohena)       :", ", ".join([f"{k} (d={v:.2f})" for k, v in top3_d.items()]))
        print("  Top 4 zmienne różnicujące ZMIENNOŚĆ (Var Ratio)   :", ", ".join([f"{k} (F={v:.1f}x)" for k, v in top3_v.items()]))

    # plot heatmaps of Cohen's d and log10(Variance Ratio) for Top 15 most sensitive variables
    top15_vars = cohen_matrix.max(axis=1).sort_values(ascending=False).head(15).index
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Identyfikacja zmiennych najbardziej różnicujących stan normalny i awarie", fontsize=14, fontweight="bold")

    sns.heatmap(cohen_matrix.loc[top15_vars], annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[0], cbar_kws={"label": "Wartość d Cohena"})
    axes[0].set_title("Miara zmiany poziomu: Współczynnik d Cohena (Top 15 zmiennych)", fontweight="bold")
    axes[0].set_ylabel("Zmienna procesowa")

    sns.heatmap(np.log10(var_ratio_matrix.loc[top15_vars]), annot=True, fmt=".2f", cmap="PuBuGn", ax=axes[1], cbar_kws={"label": "log10(Var_Awaria / Var_Norm)"})
    axes[1].set_title("Miara zmiany rozrzutu: log10(Stosunek Wariancji) [1.0 = 10x wzrost wariancji]", fontweight="bold")
    axes[1].set_ylabel("")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUTPUT_DIR / "5_identyfikacja_zmiennych_roznicujacych_5_0.png", dpi=300)
    plt.close()

    # Part B: Quantitative comparison of relationships (Pearson's r) between selected variables across states
    print("\n--- Porównanie współczynnika korelacji Pearsona (r) między zmiennymi w różnych stanach procesu ---")
    pairs = [
        ("xmeas_9", "xmv_10", "Temp. reaktora vs Zawór wody chłodzącej (Pętla regulacji temperatury)"),
        ("xmeas_1", "xmeas_7", "Przepływ składnika A vs Ciśnienie w reaktorze"),
        ("xmeas_7", "xmv_10", "Ciśnienie w reaktorze vs Zawór wody chłodzącej"),
    ]

    corr_states_rows = []
    for v1, v2, desc in pairs:
        row = {"Para zmiennych": f"{v1} - {v2}", "Relacja procesowa": desc}
        for c in ALL_CLASSES:
            sub_c = df_test_post[df_test_post["faultNumber"] == c]
            row[f"Fault_{c}"] = sub_c[v1].corr(sub_c[v2])
        corr_states_rows.append(row)

    df_corr_states = pd.DataFrame(corr_states_rows)
    print(df_corr_states.round(4).to_string(index=False))

    # scatter plots with linear regression lines comparing variable dependencies across states (0, 4, 8, 13)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    fig.suptitle("Porównanie zależności między zmiennymi w różnych stanach procesu", fontsize=14, fontweight="bold")

    states_for_scatter = [0, 4, 8, 13]
    for c in states_for_scatter:
        sub_c = df_test_post[df_test_post["faultNumber"] == c].sample(n=1500, random_state=42)
        r1 = sub_c["xmeas_9"].corr(sub_c["xmv_10"])
        sns.regplot(
            data=sub_c, x="xmeas_9", y="xmv_10", ax=axes[0], color=palette_faults[c],
            label=f"Fault {c} (r = {r1:+.3f})", scatter_kws={"alpha": 0.25, "s": 14}, line_kws={"lw": 2}
        )

        r2 = sub_c["xmeas_7"].corr(sub_c["xmv_10"])
        sns.regplot(
            data=sub_c, x="xmeas_7", y="xmv_10", ax=axes[1], color=palette_faults[c],
            label=f"Fault {c} (r = {r2:+.3f})", scatter_kws={"alpha": 0.25, "s": 14}, line_kws={"lw": 2}
        )

    axes[0].set_title("Zależność w pętli chłodzenia: xmeas_9 vs xmv_10", fontweight="bold")
    axes[0].set_xlabel(var_labels["xmeas_9"])
    axes[0].set_ylabel(var_labels["xmv_10"])
    axes[0].legend(frameon=True)

    axes[1].set_title("Zależność ciśnienia i chłodzenia: xmeas_7 vs xmv_10", fontweight="bold")
    axes[1].set_xlabel(var_labels["xmeas_7"])
    axes[1].set_ylabel(var_labels["xmv_10"])
    axes[1].legend(frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUTPUT_DIR / "6_scatter_zaleznosci_miedzy_stanami_5_0.png", dpi=300)
    plt.close()

    print(f"\n[SUKCES] Cały Etap 1 (EDA) wykonany! Wykresy znajdują się w: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()