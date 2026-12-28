from pathlib import Path

import pandas as pd

from .config import RAW_DATA_PATH
from .features import TARGET


def load_raw_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    data = pd.read_csv(path)
    if TARGET not in data.columns:
        raise ValueError(f"Required target column '{TARGET}' is missing")
    return data


def validate_data(data: pd.DataFrame) -> dict[str, int]:
    numeric = data.select_dtypes(include="number")
    return {
        "rows": len(data),
        "columns": len(data.columns),
        "duplicates": int(data.duplicated().sum()),
        "missing_cells": int(data.isna().sum().sum()),
        "infinite_numeric_cells": int((~numeric.replace([float("inf"), float("-inf")], float("nan")).notna()).sum().sum()),
    }


def clean_for_modelling(data: pd.DataFrame) -> pd.DataFrame:
    cleaned = data.drop_duplicates().copy()
    # Renovation Year=0 is a meaningful sentinel and is retained.
    return cleaned
