"""
data_loader.py
==============
Wczytywanie danych Tennessee Eastman Process (TEP, zbiór Kaggle) z plików .RData.

Oczekiwane pliki w katalogu z danymi (nazwy dopasowywane elastycznie):
    TEP_FaultFree_Training.RData   (obiekt: fault_free_training, 500 prób / symulację)
    TEP_Faulty_Training.RData      (obiekt: faulty_training,     500 prób / symulację)
    TEP_FaultFree_Testing.RData    (obiekt: fault_free_testing,  960 prób / symulację)
    TEP_Faulty_Testing.RData       (obiekt: faulty_testing,      960 prób / symulację)

Uwaga o pamięci: pyreadr wczytuje cały obiekt naraz (faulty_testing to ok. 9,6 mln wierszy,
rzędu kilku GB w RAM). Dlatego load_tep() od razu wybiera potrzebne klasy i symulacje,
Zmniejsza typy do float32 i zapisuje wynik w cache (pickle), żeby ciężkie wczytanie
wykonać tylko raz.

Wymagania: pandas, numpy, pyreadr (pip install pyreadr)
"""

from __future__ import annotations

import json
import pickle
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

# Kolumny pomocnicze (nie są cechami procesu)
META_COLS = ["faultNumber", "simulationRun", "sample"]
# Dodatkowy identyfikator przebiegu. simulationRun powtarza się w różnych klasach
# (każda klasa ma symulacje 1..500), więc jednoznaczny przebieg to para (faultNumber, simulationRun).
RUN_ID_COL = "runId"

# Długość pojedynczej symulacji w poszczególnych częściach zbioru
SAMPLES_PER_RUN = {"training": 500, "testing": 960}

# Obiekty w plikach .RData
_OBJECT_NAMES = {
    "fault_free_training": "fault_free_training",
    "faulty_training": "faulty_training",
    "fault_free_testing": "fault_free_testing",
    "faulty_testing": "faulty_testing",
}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Zwraca listę zmiennych procesowych (xmeas_*, xmv_*) w kolejności z ramki."""
    return [c for c in df.columns if c.startswith(("xmeas", "xmv"))]


# --------------------------------------------------------------------------------------
# Niskopoziomowe wczytywanie
# --------------------------------------------------------------------------------------
def _find_rdata_file(data_dir: str | Path, key: str) -> Path:
    """Znajduje plik .RData odpowiadający części zbioru (np. 'faulty_training')."""
    norm = lambda s: re.sub(r"[^a-z]", "", s.lower())
    target = norm(key)
    candidates = [
        p
        for p in Path(data_dir).iterdir()
        if p.suffix.lower() in {".rdata", ".rda"} and target in norm(p.stem)
    ]
    if not candidates:
        raise FileNotFoundError(
            f"Nie znaleziono pliku .RData dla '{key}' w katalogu {data_dir}"
        )
    if len(candidates) > 1:
        raise FileNotFoundError(
            f"Niejednoznaczne dopasowanie dla '{key}': {candidates}"
        )
    return candidates[0]


def load_rdata(path: str | Path, object_name: str | None = None) -> pd.DataFrame:
    """Wczytuje jeden obiekt (data.frame) z pliku .RData do pandas.DataFrame."""
    try:
        import pyreadr
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Do wczytania .RData potrzebny jest pakiet pyreadr: pip install pyreadr"
        ) from e

    result = pyreadr.read_r(str(path))  # OrderedDict: nazwa obiektu -> DataFrame
    if object_name is not None and object_name in result:
        return result[object_name]
    if len(result) == 1:  # plik z jednym obiektem - nazwa nie ma znaczenia
        return next(iter(result.values()))
    raise KeyError(
        f"Brak obiektu '{object_name}' w {path}. Dostępne: {list(result.keys())}"
    )


# --------------------------------------------------------------------------------------
# Wybór podzbioru i typy danych
# --------------------------------------------------------------------------------------
def _fix_meta_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """R zapisuje kolumny pomocnicze jako double - zamieniamy na int."""
    for c in META_COLS:
        df[c] = df[c].astype(np.int32)
    return df


def load_or_create_run_selection(
    available_runs: dict[int, Iterable[int]],
    faults: Iterable[int],
    n_runs: int,
    seed: int,
    selection_path: str | Path,
) -> dict[int, list[int]]:
    """
    Wczytuje zapisany wybór symulacji albo tworzy go przy pierwszym uruchomieniu.

    Wybór jest zapisywany osobno dla każdej klasy faultNumber.
    Po utworzeniu pliku JSON jego zawartość jest źródłem prawdy:
    seed nie powoduje ponownego losowania.
    """
    selection_path = Path(selection_path)
    faults = sorted(int(f) for f in faults)

    if selection_path.exists():
        with selection_path.open("r", encoding="utf-8") as file:
            saved = json.load(file)

        if sorted(saved["faults"]) != faults:
            raise ValueError(
                f"Plik {selection_path} zawiera inne klasy: {saved['faults']}. "
                f"Oczekiwano: {faults}. "
                "Usuń plik JSON, aby utworzyć nowy wybór."
            )

        if saved["n_runs"] != n_runs:
            raise ValueError(
                f"Plik {selection_path} zawiera n_runs={saved['n_runs']}, "
                f"ale podano n_runs={n_runs}. "
                "Usuń plik JSON, aby utworzyć nowy wybór."
            )

        selected_runs = {
            int(fault): [int(run) for run in runs]
            for fault, runs in saved["runs"].items()
        }

        # Kontrola kompletności i liczby zapisanych symulacji.
        for fault in faults:
            if fault not in selected_runs:
                raise ValueError(f"Brak klasy fault={fault} w pliku {selection_path}.")

            runs = selected_runs[fault]

            if len(runs) != n_runs or len(set(runs)) != n_runs:
                raise ValueError(f"Nieprawidłowy wybór runów dla fault={fault}: {runs}")

            available = set(available_runs[fault])
            missing = set(runs) - available

            if missing:
                raise ValueError(
                    f"Zapisane runy {sorted(missing)} dla fault={fault} "
                    "nie występują w aktualnych danych."
                )

        print(f"Wczytano wybór symulacji z: {selection_path}")
        return selected_runs

    # Pierwsze uruchomienie: losowanie.
    selected_runs = {}

    for fault in faults:
        runs = np.sort(np.asarray(list(available_runs[fault]), dtype=int))

        if len(runs) < n_runs:
            raise ValueError(
                f"Klasa {fault}: dostępnych symulacji {len(runs)} < żądanych {n_runs}"
            )

        # Osobne ziarno dla każdej klasy.
        # Wybór dla jednej klasy nie zależy od kolejności pozostałych klas.
        rng = np.random.default_rng(np.random.SeedSequence([seed, fault]))

        chosen = np.sort(rng.choice(runs, size=n_runs, replace=False))

        selected_runs[fault] = chosen.tolist()

    selection_path.parent.mkdir(parents=True, exist_ok=True)

    saved = {
        "seed": seed,
        "n_runs": n_runs,
        "faults": faults,
        "runs": {str(fault): runs for fault, runs in selected_runs.items()},
    }

    # Zapis atomowy: unikamy pozostawienia niekompletnego JSON-a,
    # gdyby program został przerwany podczas zapisu.
    temporary_path = selection_path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(saved, file, indent=4)

    temporary_path.replace(selection_path)

    print(f"Zapisano wybór symulacji do: {selection_path}")

    return selected_runs


def select_runs(
    df: pd.DataFrame,
    selected_runs: dict[int, list[int]],
) -> pd.DataFrame:
    """
    Wybiera całe symulacje na podstawie wcześniej ustalonego wyboru.
    Nie wykonuje żadnego losowania.
    """
    parts = []

    for fault, runs in selected_runs.items():
        selected = df[(df["faultNumber"] == fault) & (df["simulationRun"].isin(runs))]

        parts.append(selected)

    out = pd.concat(parts, ignore_index=True)

    return out.sort_values(
        ["faultNumber", "simulationRun", "sample"],
        ignore_index=True,
    )


def _load_part(
    data_dir,
    key: str,
    selected_runs: dict[int, list[int]],
) -> pd.DataFrame:
    path = _find_rdata_file(data_dir, key)
    df = load_rdata(path, _OBJECT_NAMES[key])
    df = _fix_meta_dtypes(df)

    df = select_runs(df, selected_runs)

    feats = get_feature_cols(df)
    df[feats] = df[feats].astype(np.float32)

    return df


# --------------------------------------------------------------------------------------
# Walidacja struktury
# --------------------------------------------------------------------------------------
def check_structure(
    df: pd.DataFrame, split: str, faults: list[int], n_runs: int
) -> None:
    """Sprawdza zgodność wczytanych danych z opisem projektu (rzuca ValueError przy niezgodności)."""
    expected_len = SAMPLES_PER_RUN[split]
    n_features = len(get_feature_cols(df))
    if n_features != 52:
        raise ValueError(
            f"[{split}] oczekiwano 52 zmiennych procesowych, jest {n_features}"
        )
    missing_meta = [c for c in META_COLS if c not in df.columns]
    if missing_meta:
        raise ValueError(f"[{split}] brak kolumn pomocniczych: {missing_meta}")

    classes = sorted(df["faultNumber"].unique())
    if classes != sorted([0] + faults):
        raise ValueError(
            f"[{split}] klasy {classes} != oczekiwane {sorted([0] + faults)}"
        )

    runs_per_class = df.groupby("faultNumber")["simulationRun"].nunique()
    if (runs_per_class != n_runs).any():
        raise ValueError(
            f"[{split}] liczba symulacji na klasę: {runs_per_class.to_dict()}"
        )

    sizes = df.groupby(RUN_ID_COL).size()
    if (sizes != expected_len).any():
        raise ValueError(f"[{split}] nie każda symulacja ma {expected_len} próbek")

    # ciągłość osi czasu wewnątrz każdego przebiegu
    d = (
        df.sort_values([RUN_ID_COL, "sample"])
        .groupby(RUN_ID_COL)["sample"]
        .diff()
        .dropna()
    )
    if (d != 1).any():
        raise ValueError(f"[{split}] luki w numeracji 'sample' wewnątrz przebiegów")


# --------------------------------------------------------------------------------------
# Główna funkcja
# --------------------------------------------------------------------------------------
def load_tep(
    data_dir: str | Path,
    faults: Iterable[int],
    n_runs: int = 30,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    validate: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Wczytuje dane TEP: stan normalny (faultNumber=0) + wskazane awarie.

    Wybrane numery simulationRun są zapisywane w selected_runs.json.
    Przy kolejnych uruchomieniach używany jest ten sam zapisany wybór.
    """
    faults = sorted({int(f) for f in faults} - {0})

    if not faults or not all(1 <= f <= 20 for f in faults):
        raise ValueError("faults powinno zawierać numery awarii z zakresu 1-20")

    all_faults = [0] + faults

    # Katalog na wybór runów i cache.
    storage_dir = Path(cache_dir) if cache_dir is not None else Path(data_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)

    selection_path = storage_dir / "selected_runs.json"

    # Wersja v2 cache: wyniki sprzed wprowadzenia zapisu runów
    # nie zostaną omyłkowo wykorzystane.
    cache_file = storage_dir / (
        f"tep_v2_f{'-'.join(map(str, faults))}_n{n_runs}_s{seed}.pkl"
    )

    # --------------------------------------------------
    # 1. Jeśli mamy zarówno wybór runów, jak i cache,
    #    możemy od razu zwrócić zapisane dane.
    # --------------------------------------------------
    if cache_file.exists() and selection_path.exists():
        with selection_path.open("r", encoding="utf-8") as file:
            saved = json.load(file)

        if sorted(saved["faults"]) != all_faults or saved["n_runs"] != n_runs:
            raise ValueError(
                "Konfiguracja selected_runs.json nie zgadza się "
                "z parametrami load_tep()."
            )

        with cache_file.open("rb") as file:
            train, test = pickle.load(file)

        print(f"Wczytano dane z cache: {cache_file}")
        print(f"Wczytano wybór runów z: {selection_path}")

        return train, test

    # --------------------------------------------------
    # 2. Wczytanie danych treningowych.
    #    Potrzebujemy ich, aby poznać dostępne simulationRun.
    # --------------------------------------------------
    train_normal = load_rdata(
        _find_rdata_file(data_dir, "fault_free_training"),
        _OBJECT_NAMES["fault_free_training"],
    )
    train_faulty = load_rdata(
        _find_rdata_file(data_dir, "faulty_training"),
        _OBJECT_NAMES["faulty_training"],
    )

    train_normal = _fix_meta_dtypes(train_normal)
    train_faulty = _fix_meta_dtypes(train_faulty)

    # Dostępne numery symulacji dla każdej klasy.
    available_runs = {}

    available_runs[0] = np.sort(train_normal["simulationRun"].unique()).tolist()

    for fault in faults:
        available_runs[fault] = np.sort(
            train_faulty.loc[
                train_faulty["faultNumber"] == fault,
                "simulationRun",
            ].unique()
        ).tolist()

    # --------------------------------------------------
    # 3. Wczytanie lub utworzenie wyboru runów.
    # --------------------------------------------------
    selected_runs = load_or_create_run_selection(
        available_runs=available_runs,
        faults=all_faults,
        n_runs=n_runs,
        seed=seed,
        selection_path=selection_path,
    )

    # --------------------------------------------------
    # 4. Wybór tych samych symulacji dla treningu.
    # --------------------------------------------------
    train_normal = select_runs(
        train_normal,
        {0: selected_runs[0]},
    )

    train_faulty = select_runs(
        train_faulty,
        {fault: selected_runs[fault] for fault in faults},
    )

    train = pd.concat(
        [train_normal, train_faulty],
        ignore_index=True,
    )

    # --------------------------------------------------
    # 5. Wczytanie danych testowych i użycie tego samego
    #    wyboru simulationRun.
    # --------------------------------------------------
    test_normal = _load_part(
        data_dir,
        "fault_free_testing",
        {0: selected_runs[0]},
    )

    test_faulty = _load_part(
        data_dir,
        "faulty_testing",
        {fault: selected_runs[fault] for fault in faults},
    )

    test = pd.concat(
        [test_normal, test_faulty],
        ignore_index=True,
    )

    # --------------------------------------------------
    # 6. Typy danych i identyfikatory przebiegów.
    # --------------------------------------------------
    train = train.sort_values(
        ["faultNumber", "simulationRun", "sample"],
        ignore_index=True,
    )

    test = test.sort_values(
        ["faultNumber", "simulationRun", "sample"],
        ignore_index=True,
    )

    for df in (train, test):
        df[RUN_ID_COL] = (
            df["faultNumber"].astype(np.int64) * 10_000 + df["simulationRun"]
        ).astype(np.int64)

    # --------------------------------------------------
    # 7. Walidacja.
    # --------------------------------------------------
    if validate:
        check_structure(train, "training", faults, n_runs)
        check_structure(test, "testing", faults, n_runs)

    # --------------------------------------------------
    # 8. Zapis cache.
    # --------------------------------------------------
    with cache_file.open("wb") as file:
        pickle.dump(
            (train, test),
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print(f"Zapisano dane do cache: {cache_file}")

    del train_normal, train_faulty
    del test_normal, test_faulty

    return train, test


if __name__ == "__main__":
    train, test = load_tep(
        "data", faults=[4, 6, 8, 13, 15], n_runs=30, seed=42, cache_dir="cache"
    )
    print("train:", train.shape, "| test:", test.shape)
    print(train.groupby("faultNumber")["simulationRun"].nunique())
