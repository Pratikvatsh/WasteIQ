"""Score the bundled model on the images it never saw during training.

Rebuilds the notebook's 80/20 split (same file order, random_state=42) and evaluates
the 1,998 held-out images with the same preprocessing the app uses.

Usage: python scripts/evaluate.py [--model models/waste_classifier.h5]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from classifier import CLASS_NAMES, load_classifier, model_input_size, preprocess  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def list_images(data_dir: Path) -> tuple[list[Path], np.ndarray]:
    """All labelled images, in the order the notebook loaded them.

    The notebook ran on Windows, where os.listdir returns names sorted case-insensitively.
    Sorting the same way rebuilds that order on any operating system.
    """
    paths, labels = [], []
    for label, class_name in enumerate(CLASS_NAMES):
        for path in sorted((data_dir / class_name).iterdir(), key=lambda p: p.name.upper()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                paths.append(path)
                labels.append(label)
    return paths, np.array(labels)


def held_out_split(data_dir: Path) -> tuple[list[Path], np.ndarray]:
    from sklearn.model_selection import train_test_split

    paths, labels = list_images(data_dir)
    _, test_index = train_test_split(np.arange(len(paths)), test_size=0.2, random_state=42)
    return [paths[i] for i in test_index], labels[test_index]


def evaluate(model_path: Path | None = None, data_dir: Path = ROOT / "data" / "raw", batch_size: int = 64):
    """Return (accuracy, true labels, predicted labels) on the held-out split."""
    model, _, input_format = load_classifier(model_path)
    size = model_input_size(model)
    paths, y_true = held_out_split(data_dir)
    y_pred = []
    for start in range(0, len(paths), batch_size):
        batch = np.concatenate([preprocess(Image.open(p), input_format, size) for p in paths[start:start + batch_size]])
        y_pred.extend(np.argmax(model.predict(batch, verbose=0), axis=1))
    y_pred = np.array(y_pred)
    return float((y_pred == y_true).mean()), y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()

    from sklearn.metrics import classification_report, confusion_matrix

    accuracy, y_true, y_pred = evaluate(args.model)
    print(f"Held-out images: {len(y_true)}")
    print(f"Accuracy: {accuracy:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3))
    print("Confusion matrix (rows = true class, columns = predicted):")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
