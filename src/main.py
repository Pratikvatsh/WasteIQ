from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image

from impact import get_impact


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "waste_classifier.h5"
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def load_classifier(model_path: Path):
    try:
        from tensorflow.keras.models import load_model
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow is not installed in this Python environment. "
            "Use the Python 3.10 environment that has TensorFlow, or install tensorflow."
        ) from exc

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return load_model(model_path)


def model_input_size(model) -> tuple[int, int]:
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, list):
        shape = shape[0]
    if not shape or len(shape) < 3:
        return 128, 128
    return int(shape[2] or 128), int(shape[1] or 128)


def preprocess_image(image_path: Path, model) -> np.ndarray:
    width, height = model_input_size(model)
    image = Image.open(image_path).convert("RGB").resize((width, height))
    array = np.asarray(image, dtype=np.float32)

    first_layer = model.layers[0].__class__.__name__.lower() if getattr(model, "layers", None) else ""
    if first_layer not in {"lambda", "rescaling", "normalization"}:
        array = array / 255.0

    return np.expand_dims(array, axis=0)


def predict_image(image_path: Path, model) -> tuple[str, float, np.ndarray]:
    batch = preprocess_image(image_path, model)
    probabilities = np.asarray(model.predict(batch, verbose=0))[0]
    index = int(np.argmax(probabilities))
    return CLASS_NAMES[index], float(probabilities[index]), probabilities


def main() -> None:
    parser = ArgumentParser(description="Predict the waste category for a single image.")
    parser.add_argument("image", nargs="?", default=PROJECT_ROOT / "src" / "test.jpg", type=Path)
    parser.add_argument("--model", default=MODEL_PATH, type=Path)
    args = parser.parse_args()

    model = load_classifier(args.model)
    waste_type, confidence, probabilities = predict_image(args.image, model)
    impact = get_impact(waste_type)

    print(f"Image: {args.image}")
    print(f"Model: {args.model}")
    print(f"Prediction: {waste_type}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print("\nClass probabilities:")
    for class_name, probability in sorted(zip(CLASS_NAMES, probabilities), key=lambda item: item[1], reverse=True):
        print(f"  {class_name:10s} {probability * 100:6.2f}%")

    if impact:
        print("\nEnvironmental impact:")
        print(f"  Recyclability: {impact['recyclability']}%")
        print(f"  CO2 if landfilled: {impact['co2_landfill']} kg")
        print(f"  Impact level: {impact['impact']}")
        print(f"  Recommended action: {impact['suggestion']}")


if __name__ == "__main__":
    main()
