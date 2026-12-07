from argparse import ArgumentParser
from pathlib import Path

from PIL import Image

from classifier import CLASS_NAMES, PROJECT_ROOT, load_classifier, predict
from impact import get_impact


def shown(path: Path) -> str:
    """Print paths inside the project relative to its root, with forward slashes."""
    path = Path(path).resolve()
    return (path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path).as_posix()


def main() -> None:
    parser = ArgumentParser(description="Predict the waste category for a single image.")
    parser.add_argument("image", nargs="?", default=PROJECT_ROOT / "samples" / "glass-bottle.jpg", type=Path)
    parser.add_argument("--model", type=Path, default=None,
                        help="model file; defaults to models/waste_classifier_mobilenetv2.keras if present, "
                             "otherwise models/waste_classifier.h5")
    args = parser.parse_args()

    model, model_path, input_format = load_classifier(args.model)
    waste_type, confidence, probabilities = predict(model, Image.open(args.image), input_format)
    impact = get_impact(waste_type)

    print(f"Image: {shown(args.image)}")
    print(f"Model: {shown(model_path)}")
    print(f"Prediction: {waste_type}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print("\nClass probabilities:")
    for class_name, probability in sorted(zip(CLASS_NAMES, probabilities), key=lambda item: item[1], reverse=True):
        print(f"  {class_name:10s} {probability * 100:6.2f}%")

    if impact:
        print("\nDisposal:")
        print(f"  Bin: {impact['bin']}")
        print(f"  Recyclability: {impact['recyclability']}%")
        print(f"  CO2 impact: {impact['co2']} kg per item (rough estimate)")
        print(f"  {impact['recommendation']}")


if __name__ == "__main__":
    main()
