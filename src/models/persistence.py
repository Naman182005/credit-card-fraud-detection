import warnings
from pathlib import Path

import joblib
import sklearn

BUNDLE_KEYS = {"model", "model_key", "threshold", "background", "reference", "metadata"}


class ModelNotAvailableError(RuntimeError):
    pass


def save_bundle(bundle: dict, path: Path) -> Path:
    missing = BUNDLE_KEYS - set(bundle)
    if missing:
        raise ValueError(f"Model bundle is missing: {sorted(missing)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ModelNotAvailableError(f"No trained model at {path}. Run the training script first.")
    try:
        bundle = joblib.load(path)
    except Exception as error:
        raise ModelNotAvailableError(
            f"The model file could not be loaded ({type(error).__name__}). Retrain in this environment."
        ) from error
    if not isinstance(bundle, dict) or BUNDLE_KEYS - set(bundle):
        raise ModelNotAvailableError("The model file has an unexpected structure. Retrain the model.")
    trained_with = bundle["metadata"].get("versions", {}).get("scikit-learn")
    if trained_with and trained_with != sklearn.__version__:
        warnings.warn(
            f"Model was trained with scikit-learn {trained_with}, running {sklearn.__version__}. Retrain.",
            stacklevel=2,
        )
    return bundle
