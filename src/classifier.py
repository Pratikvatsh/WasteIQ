"""Model loading and prediction shared by the Streamlit app (app.py) and the CLI (main.py)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# A model only works with the input format it was trained on, so each one is paired with it:
# - "bgr_scaled": the bundled model from notebooks/train_mobilenetv2.ipynb. It was trained on
#   OpenCV images (BGR channel order) scaled to the -1..1 range.
# - "rgb_raw": a model saved by src/train_model.py. It does its own MobileNetV2 preprocessing,
#   so it takes plain RGB pixels in the 0..255 range.
DEFAULT_MODELS = [
    (PROJECT_ROOT / "models" / "waste_classifier_mobilenetv2.keras", "rgb_raw"),
    (PROJECT_ROOT / "models" / "waste_classifier.h5", "bgr_scaled"),
]


def input_format_for(model_path: Path) -> str:
    """.keras files come from src/train_model.py, .h5 files from the notebook."""
    return "rgb_raw" if Path(model_path).suffix == ".keras" else "bgr_scaled"


def find_model() -> tuple[Path, str]:
    for path, input_format in DEFAULT_MODELS:
        if path.exists():
            return path, input_format
    raise FileNotFoundError("No model found. Expected models/waste_classifier.h5.")


def load_classifier(model_path: Path | None = None):
    """Return (model, model_path, input_format)."""
    try:
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise RuntimeError("TensorFlow is not installed. Run: pip install -r requirements.txt") from exc

    if model_path is None:
        model_path, input_format = find_model()
    else:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        input_format = input_format_for(model_path)
    return load_model(model_path, compile=False), model_path, input_format


def model_input_size(model) -> tuple[int, int]:
    """(width, height) the model expects."""
    shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
    return int(shape[2] or 128), int(shape[1] or 128)


def preprocess(image: Image.Image, input_format: str, size: tuple[int, int] = (128, 128)) -> np.ndarray:
    """Turn a PIL image into a batch of one, matching how the model's training images were prepared."""
    rgb = np.asarray(image.convert("RGB"))
    if input_format == "bgr_scaled":
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        resized = cv2.resize(bgr, size)  # same resize the notebook used
        array = resized.astype(np.float32) / 127.5 - 1.0
    elif input_format == "rgb_raw":
        array = cv2.resize(rgb, size).astype(np.float32)
    else:
        raise ValueError(f"Unknown input format: {input_format}")
    return array[np.newaxis]


def predict(model, image: Image.Image, input_format: str) -> tuple[str, float, np.ndarray]:
    """Return (class name, confidence 0..1, probabilities for all six classes)."""
    batch = preprocess(image, input_format, model_input_size(model))
    probabilities = np.asarray(model.predict(batch, verbose=0))[0]
    index = int(np.argmax(probabilities))
    return CLASS_NAMES[index], float(probabilities[index]), probabilities
