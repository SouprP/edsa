import gc
from pathlib import Path
import pandas as pd
import pyreadr

# chosen fault numbers and simulation runs
SELECTED_RUNS = {
    0: [41, 43, 46, 63, 90, 97, 183, 200, 206, 209, 221, 222, 246, 250, 254, 273, 310, 320, 334, 348, 356, 366, 369, 383, 387, 409, 410, 411, 458, 471],
    4: [41, 43, 46, 63, 90, 97, 183, 200, 206, 209, 221, 222, 246, 250, 254, 273, 310, 320, 334, 348, 356, 366, 369, 383, 387, 409, 410, 411, 458, 471],
    6: [37, 49, 64, 80, 92, 111, 156, 162, 174, 178, 196, 216, 225, 226, 232, 277, 313, 322, 329, 334, 349, 353, 384, 413, 433, 436, 460, 463, 499, 500],
    8: [16, 18, 38, 44, 55, 107, 116, 117, 137, 149, 171, 203, 208, 215, 225, 268, 271, 272, 274, 277, 295, 306, 311, 317, 368, 388, 408, 425, 485, 494],
    13: [43, 58, 73, 76, 80, 116, 133, 146, 167, 168, 177, 181, 184, 214, 228, 237, 246, 296, 306, 331, 333, 348, 383, 426, 445, 450, 469, 475, 476, 478],
    15: [21, 41, 46, 51, 67, 71, 85, 87, 88, 92, 146, 150, 161, 201, 204, 241, 279, 291, 298, 302, 311, 313, 324, 333, 365, 381, 393, 461, 494, 500],
}

# fault names
FAULT_NAMES = {
    0: "Stan Normalny (Fault 0)",
    4: "Fault 4: Temp. wody chłodzącej reaktor (Step)",
    6: "Fault 6: Utrata dopływu składnika A (Step)",
    8: "Fault 8: Losowe zmiany składu A, B, C (Random)",
    13: "Fault 13: Zmiana kinetyki reakcji (Slow drift)",
    15: "Fault 15: Zacinanie zaworu skraplacza (Sticking)",
}


def optimize_dataframe_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Converts 64-bit types to 32/16-bit types to save RAM usage."""
    for col in df.columns:
        # print(df[col].dtype)
        if df[col].dtype == "float64":
            df[col] = df[col].astype("float32")
        elif df[col].dtype in ["int64", "int32"]:
            df[col] = df[col].astype("int16")
    return df


def _read_single_rdata(filename: str, data_dir: Path) -> pd.DataFrame:
    """Loads in .RData file, if not found throws an error."""
    path_obj = data_dir / filename

    if not path_obj.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku '{filename}'.")

    print(f"[utils] Wczytywanie pliku RData: {path_obj.name} (proszę czekać)...")
    result = pyreadr.read_r(str(path_obj))
    df = list(result.values())[0]
    return optimize_dataframe_memory(df)


def _filter_selected_runs(df: pd.DataFrame, runs_dict: dict) -> pd.DataFrame:
    """Filters the pandas DataFrame so that each faultNumber only has 30 simulations."""
    filtered_chunks = []
    for fault_num, run_list in runs_dict.items():
        chunk = df[(df["faultNumber"] == fault_num) & (df["simulationRun"].isin(run_list))]
        if not chunk.empty:
            filtered_chunks.append(chunk)
    return pd.concat(filtered_chunks, ignore_index=True)


def load_tep_subset(data_dir: str | Path, dataset_type: str = "testing", use_cache: bool = True) -> pd.DataFrame:
    """Loads in and filters chosen dataset (training or testing) - 6 classes x 30 sims.

    - For 'training' returns exactly 90 000 rows (6 classes * 30 sims * 500 samples).
    - For 'testing' returns exactly 172 800 rows (6 classes * 30 sims * 960 samples).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_type = dataset_type.lower()
    suffix = "Training" if dataset_type == "training" else "Testing"

    cache_path = data_dir / f"cache_tep_{dataset_type}_6classes_30runs.parquet"
    if use_cache and cache_path.exists():
        print(f"[utils] Wczytano z szybkiego pliku cache: {cache_path.name}")
        return pd.read_parquet(cache_path)

    # load in and filter fault 0
    df_ff = _read_single_rdata(f"TEP_FaultFree_{suffix}.RData", data_dir)
    df_ff = df_ff[df_ff["simulationRun"].isin(SELECTED_RUNS[0])].copy()

    # load in and filter other fault numbers
    df_faulty = _read_single_rdata(f"TEP_Faulty_{suffix}.RData", data_dir)
    fault_dict_only = {k: v for k, v in SELECTED_RUNS.items() if k != 0}
    df_faulty = _filter_selected_runs(df_faulty, fault_dict_only)

    # combine and sort
    df_combined = pd.concat([df_ff, df_faulty], ignore_index=True)
    df_combined = df_combined.sort_values(["faultNumber", "simulationRun", "sample"]).reset_index(drop=True)

    del df_ff, df_faulty
    gc.collect()

    if use_cache:
        print(f"[utils] Zapisywanie przefiltrowanego zbioru do cache: {cache_path.name}")
        df_combined.to_parquet(cache_path, index=False)

    return df_combined


def load_all_project_data(data_dir: str | Path, use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns a tuple (df_train, df_test) matching section 2.4 of the instructions (90,000 + 172,800 = 262,800 rows)."""
    df_train = load_tep_subset(data_dir, dataset_type="training", use_cache=use_cache)
    df_test = load_tep_subset(data_dir, dataset_type="testing", use_cache=use_cache)
    return df_train, df_test


def get_feature_columns(df: pd.DataFrame) -> tuple[list, list, list]:
    """Returns lists of column names: all process features (52), measured variables (41 xmeas), and manipulated variables (11 xmv)."""
    xmeas_cols = [c for c in df.columns if c.startswith("xmeas_")]
    xmv_cols = [c for c in df.columns if c.startswith("xmv_")]
    all_features = xmeas_cols + xmv_cols
    return all_features, xmeas_cols, xmv_cols