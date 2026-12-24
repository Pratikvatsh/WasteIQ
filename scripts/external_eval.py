"""Check TrashNet attribution and evaluate the frozen notebook model on RealWaste.

Supply the original dataset-resized.zip and realwaste.zip archives. No files
are extracted. See README for the label mapping and provenance limitations.
"""
import argparse
import hashlib
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from classifier import CLASS_NAMES, load_classifier, model_input_size, preprocess
from evaluate import list_images

# Only exact material names. The classifier may still predict "trash".
MATERIALS = {"cardboard", "glass", "metal", "paper", "plastic"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def images(archive):
    for name in sorted(archive.namelist()):
        path = PurePosixPath(name)
        if path.suffix.lower() == ".jpg" and not path.name.startswith("."):
            yield name, path.parent.name.lower()


def verify_sources(paths, archive):
    local = defaultdict(list)
    for path in paths:
        local[digest(path.read_bytes())].append(path)
    with ZipFile(archive) as source:
        files = [(name, label) for name, label in images(source) if label in CLASS_NAMES]
        if len(files) != 2527:
            raise ValueError(f"Unexpected TrashNet image count: {len(files)}")
        matched = set()
        for name, label in files:
            for path in local.get(digest(source.read(name)), []):
                if path.parent.name == label and path.name == PurePosixPath(name).name:
                    matched.add(path)
    print(f"TrashNet name, class and byte matches: {len(matched)}/{len(paths)}")
    print("Unmatched by class:", dict(Counter(p.parent.name for p in paths if p not in matched)))


def prepare(raw, fmt, size):
    with Image.open(io.BytesIO(raw)) as image:
        return preprocess(image, fmt, size)


def benchmark(archive, model_path):
    paths, _ = list_images(ROOT / "data" / "raw")
    model, _, fmt = load_classifier(model_path)
    size = model_input_size(model)
    # Compare the exact tensors seen by the network, including resizing.
    known = {digest(prepare(p.read_bytes(), fmt, size).tobytes()) for p in paths}
    seen = set()
    excluded = Counter()
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    batch, labels = [], []

    def flush():
        if batch:
            predictions = model.predict(np.concatenate(batch), verbose=0).argmax(axis=1)
            for label, prediction in zip(labels, predictions):
                matrix[label, prediction] += 1
            batch.clear()
            labels.clear()

    with ZipFile(archive) as source:
        for name, label in images(source):
            if label not in MATERIALS:
                excluded["unmapped"] += 1
                continue
            tensor = prepare(source.read(name), fmt, size)
            key = digest(tensor.tobytes())
            if key in known:
                excluded["in repository"] += 1
                continue
            if key in seen:
                excluded["repeated external"] += 1
                continue
            seen.add(key)
            labels.append(CLASS_NAMES.index(label))
            batch.append(tensor)
            if len(batch) == 64:
                flush()
    flush()
    if any(matrix[CLASS_NAMES.index(label)].sum() == 0 for label in MATERIALS):
        raise ValueError("Expected examples of all five shared materials")
    print("Excluded:", dict(excluded))
    print("True rows and predicted columns:", CLASS_NAMES)
    print(matrix)
    print(f"RealWaste correct: {matrix.trace()}/{matrix.sum()} ({matrix.trace()/matrix.sum():.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trashnet", type=Path, required=True)
    parser.add_argument("--realwaste", type=Path, required=True)
    args = parser.parse_args()
    model_path = ROOT / "models" / "waste_classifier.h5"
    for path in [model_path, args.trashnet, args.realwaste]:
        with path.open("rb") as stream:
            sha = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
        print(path.name, sha.hexdigest())
    verify_sources(list_images(ROOT / "data" / "raw")[0], args.trashnet)
    benchmark(args.realwaste, model_path)
