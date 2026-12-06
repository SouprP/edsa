__all__ = [
    "FAULT_NAMES",
    "META_COLS",
    "RUN_ID_COL",
    "SAMPLES_PER_RUN",
    "check_structure",
    "get_feature_cols",
    "get_feature_columns",
    "load_tep",
]


def __getattr__(name: str):
    if name in __all__:
        from . import data_loader

        return getattr(data_loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
