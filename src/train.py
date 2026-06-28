from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from src.data_preprocessing import DEFAULT_DATA_URL, TARGET_COLUMN, load_housing_data, prepare_features
from src.utils import DEFAULT_MODEL_PATH, regression_metrics, save_artifact


def train_model(
    data_source: str | Path = DEFAULT_DATA_URL,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    test_size: float = 0.2,
    random_state: int = 1,
) -> Tuple[Dict[str, float], object]:
    """Train a regression model on the Chennai housing dataset."""

    raw_df = load_housing_data(data_source)
    X, y, feature_columns = prepare_features(raw_df, target_column=TARGET_COLUMN)

    if y is None:
        raise ValueError(f"Target column '{TARGET_COLUMN}' was not found in the dataset.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    model = RandomForestRegressor(n_estimators=200, random_state=random_state)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = regression_metrics(y_test, predictions)

    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "metrics": metrics,
        "target_column": TARGET_COLUMN,
    }
    save_artifact(artifact, model_path)
    return metrics, artifact

