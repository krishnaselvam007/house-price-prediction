from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_DATA_URL = (
    "https://raw.githubusercontent.com/krishnaselvam007/Guvi-assignment/main/"
    "chennai-hpp-proj-1.csv"
)
TARGET_COLUMN = "SALES_PRICE"
RAW_REQUIRED_COLUMNS = [
    "AREA",
    "INT_SQFT",
    "DATE_SALE",
    "DATE_BUILD",
    "DIST_MAINROAD",
    "N_BEDROOM",
    "N_BATHROOM",
    "N_ROOM",
    "SALE_COND",
    "PARK_FACIL",
    "BUILDTYPE",
    "UTILITY_AVAIL",
    "STREET",
    "MZZONE",
    "QS_ROOMS",
    "QS_BATHROOM",
    "QS_BEDROOM",
    "QS_OVERALL",
]

TEXT_REPLACEMENTS = {
    "AREA": {
        "Karapakam": "Karapakkam",
        "Ann Nagar": "Anna Nagar",
        "Ana Nagar": "Anna Nagar",
        "Adyr": "Adyar",
        "Velchery": "Velachery",
        "Chrompt": "Chrompet",
        "Chrmpet": "Chrompet",
        "Chormpet": "Chrompet",
        "KKNagar": "KK Nagar",
        "TNagar": "T Nagar",
    },
    "SALE_COND": {
        "Adj Land": "AdjLand",
        "Partiall": "Partial",
        "PartiaLl": "Partial",
        "Ab Normal": "AbNormal",
        "Normal Sale": "Normal",
    },
    "PARK_FACIL": {"Noo": "No"},
    "BUILDTYPE": {"Comercial": "Commercial", "Other": "Others"},
    "UTILITY_AVAIL": {"All Pub": "AllPub", "NoSewr": "NoSeWa", "NoSewr ": "NoSeWa"},
    "STREET": {"Pavd": "Paved", "NoAccess": "No Access"},
}

ORDINAL_MAPPINGS = {
    "PARK_FACIL": {"No": 0, "Yes": 1},
    "AREA": {
        "Karapakkam": 1,
        "Adyar": 2,
        "Chrompet": 3,
        "Velachery": 4,
        "KK Nagar": 5,
        "Anna Nagar": 6,
        "T Nagar": 7,
    },
    "SALE_COND": {"Partial": 1, "Family": 2, "AbNormal": 3, "Normal": 4, "AdjLand": 5},
    "UTILITY_AVAIL": {"ELO": 1, "NoSeWa": 2, "NoSewr": 3, "AllPub": 4},
    "STREET": {"No Access": 1, "Paved": 2, "Gravel": 3},
    "MZZONE": {"A": 1, "C": 2, "I": 3, "RH": 4, "RL": 5, "RM": 6},
}

DROP_COLUMNS = ["PRT_ID", "REG_FEE", "COMMIS"]


def load_housing_data(source: str | Path = DEFAULT_DATA_URL) -> pd.DataFrame:
    """Load the Chennai housing dataset from a URL or local CSV file."""

    return pd.read_csv(source)


def _validate_input_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def _clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].astype("string").str.strip()
    return df


def _apply_replacements(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column, replacements in TEXT_REPLACEMENTS.items():
        if column in df.columns:
            df[column] = df[column].replace(replacements)
    return df


def _convert_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if {"DATE_SALE", "DATE_BUILD"}.issubset(df.columns):
        sale_date = pd.to_datetime(df["DATE_SALE"], dayfirst=True, errors="coerce")
        build_date = pd.to_datetime(df["DATE_BUILD"], dayfirst=True, errors="coerce")
        df["BUILD_AGE_YEAR"] = ((sale_date - build_date).dt.days / 365).round().astype("Int64")
        df = df.drop(columns=["DATE_SALE", "DATE_BUILD"])
    return df


def _fill_modes(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    for column in columns:
        if column in df.columns:
            mode_series = df[column].mode(dropna=True)
            if not mode_series.empty:
                df[column] = df[column].fillna(mode_series.iloc[0])
    return df


def clean_housing_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook's cleaning and feature engineering steps."""

    _validate_input_columns(df, [c for c in RAW_REQUIRED_COLUMNS if c != TARGET_COLUMN])
    df = df.copy()
    df = _clean_text_columns(df)
    df = _apply_replacements(df)
    df = _convert_date_columns(df)

    for column in ["N_BATHROOM", "N_BEDROOM", "QS_OVERALL"]:
        if column in df.columns:
            df = _fill_modes(df, [column])
            df[column] = pd.to_numeric(df[column], errors="coerce")
            df[column] = df[column].fillna(df[column].mode(dropna=True).iloc[0]).astype(int)

    for column in ["QS_ROOMS", "QS_BATHROOM", "QS_BEDROOM"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ["INT_SQFT", "DIST_MAINROAD", "N_ROOM", TARGET_COLUMN, "REG_FEE", "COMMIS"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = _fill_modes(df, ["AREA", "SALE_COND", "PARK_FACIL", "BUILDTYPE", "UTILITY_AVAIL", "STREET", "MZZONE"])

    for column, mapping in ORDINAL_MAPPINGS.items():
        if column in df.columns:
            df[column] = df[column].replace(mapping)
            df[column] = pd.to_numeric(df[column], errors="coerce")
            if df[column].isna().any():
                mode_series = df[column].mode(dropna=True)
                if not mode_series.empty:
                    df[column] = df[column].fillna(mode_series.iloc[0])
            df[column] = df[column].astype(int)

    if "BUILDTYPE" in df.columns:
        df = pd.get_dummies(df, columns=["BUILDTYPE"], prefix="BUILDTYPE")

    df = df.drop(columns=[column for column in DROP_COLUMNS if column in df.columns])

    if "BUILD_AGE_YEAR" in df.columns:
        df["BUILD_AGE_YEAR"] = df["BUILD_AGE_YEAR"].fillna(df["BUILD_AGE_YEAR"].median()).astype(int)

    return df


def prepare_features(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    feature_columns: Optional[list[str]] = None,
) -> Tuple[pd.DataFrame, Optional[pd.Series], list[str]]:
    """Return a model-ready feature matrix, target series, and feature names."""

    cleaned = clean_housing_data(df)
    y = None
    if target_column in cleaned.columns:
        y = cleaned[target_column].astype(float)
        cleaned = cleaned.drop(columns=[target_column])

    X = cleaned.copy()
    if feature_columns is not None:
        X = X.reindex(columns=feature_columns, fill_value=0)
    else:
        feature_columns = list(X.columns)

    return X, y, feature_columns


