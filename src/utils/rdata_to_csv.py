from __future__ import annotations

from pathlib import Path

import pandas as pd


# ----------------------------------------------------------------------
# Konfiguracja
# ----------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT
OUTPUT_DIR = DATA_DIR / "csv"

RDATA_FILES = [
    "TEP_FaultFree_Training.RData",
    "TEP_Faulty_Training.RData",
    "TEP_FaultFree_Testing.RData",
    "TEP_Faulty_Testing.RData",
]


def load_rdata(path: Path) -> pd.DataFrame:
    """Wczytuje DataFrame z pliku .RData."""
    try:
        import pyreadr
    except ImportError as exc:
        raise ImportError(
            "Brak pakietu pyreadr. Zainstaluj: pip install pyreadr"
        ) from exc

    print(f"\nWczytywanie: {path}")
    result = pyreadr.read_r(str(path))

    if not result:
        raise ValueError(f"Plik {path} nie zawiera żadnego obiektu.")

    dataframes = [obj for obj in result.values() if isinstance(obj, pd.DataFrame)]

    if len(dataframes) != 1:
        raise ValueError(
            f"Nie można jednoznacznie wybrać DataFrame z {path}. "
            f"Obiekty: {list(result.keys())}"
        )

    return dataframes[0]


def convert_file(rdata_path: Path) -> Path:
    """Konwertuje jeden plik .RData do .CSV."""
    df = load_rdata(rdata_path)

    output_path = OUTPUT_DIR / f"{rdata_path.stem}.csv"

    print(f"  Rozmiar: {df.shape[0]:,} wierszy x {df.shape[1]} kolumn")
    print(f"  Zapisywanie: {output_path}")

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    print(f"  OK: {output_path}")
    del df

    return output_path


def main() -> None:
    print("=" * 70)
    print("TEP: RData -> CSV")
    print("=" * 70)

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Nie znaleziono katalogu danych: {DATA_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    converted = 0

    for filename in RDATA_FILES:
        rdata_path = DATA_DIR / filename

        if not rdata_path.exists():
            print(f"\nPOMINIĘTO: nie znaleziono {rdata_path}")
            continue

        convert_file(rdata_path)
        converted += 1

    print("\n" + "=" * 70)
    print(f"Zakończono. Skonwertowano plików: {converted}")
    print(f"CSV znajdują się w: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
