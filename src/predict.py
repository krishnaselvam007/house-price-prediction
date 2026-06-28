from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.data_preprocessing import TARGET_COLUMN, prepare_features
from src.utils import DEFAULT_MODEL_PATH, load_artifact


def predict_price(sample: Dict[str, Any] | pd.DataFrame, model_path: str | Path = DEFAULT_MODEL_PATH) -> float | list[float]:
    """Predict house price from a raw sample dict or dataframe."""

    artifact = load_artifact(model_path)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]

    if isinstance(sample, dict):
        input_df = pd.DataFrame([sample])
    else:
        input_df = sample.copy()

    X, _, _ = prepare_features(input_df, target_column=TARGET_COLUMN, feature_columns=feature_columns)
    predictions = model.predict(X)
    return float(predictions[0]) if len(predictions) == 1 else predictions.tolist()

