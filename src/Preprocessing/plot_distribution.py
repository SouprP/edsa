import matplotlib.pyplot as plt
import pandas as pd

from src.utils.data_loader import load_tep

# Konfiguracja
DATA_DIR = ""
CACHE_DIR = "cache"
FAULTS = [4, 6, 8, 13, 15]
N_RUNS = 30
SEED = 42

FEATURE = "xmeas_1"

# Wczytanie danych treningowych
train_df, test_df = load_tep(
    data_dir=DATA_DIR,
    faults=FAULTS,
    n_runs=N_RUNS,
    seed=SEED,
    cache_dir=CACHE_DIR,
)

# Wybór klas 0 i 6
normal = train_df.loc[train_df["faultNumber"] == 0, FEATURE]

fault_15 = train_df.loc[train_df["faultNumber"] == 15, FEATURE]

# Wspólne przedziały histogramu
bins = 50
bin_edges = (
    pd.Series(pd.concat([normal, fault_15]))
    .quantile([i / bins for i in range(bins + 1)])
    .unique()
)

# Wykres
plt.figure(figsize=(10, 6))

plt.hist(
    normal, bins=bin_edges, alpha=0.6, label="Klasa 0 (stan normalny)", density=True
)

plt.hist(fault_15, bins=bin_edges, alpha=0.6, label="Klasa 15 (awaria)", density=True)

plt.title(f"Porównanie rozkładu zmiennej {FEATURE}")
plt.xlabel("Wartość zmiennej")
plt.ylabel("Gęstość")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("results/xmeas_1_comparison_fault_0_15.png", dpi=300)
plt.show()
