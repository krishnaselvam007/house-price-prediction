from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "chennai_house_price_model.joblib"


def ensure_parent_dir(path: str | Path) -> Path:
    """Create the parent folder for a path if it does not exist."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_artifact(artifact: Dict[str, Any], path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Persist a Python object with joblib."""

    path = ensure_parent_dir(path)
    joblib.dump(artifact, path)
    return path


def load_artifact(path: str | Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Load a saved artifact from disk."""

    return joblib.load(Path(path))


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """Return a standard set of regression metrics."""

    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    return {
        "r2": r2,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


