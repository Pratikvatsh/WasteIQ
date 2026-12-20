import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from classifier import CLASS_NAMES, input_format_for, load_classifier, predict, preprocess  # noqa: E402


def test_bgr_scaled_flips_channels_and_scales_to_minus_one_one():
    red = Image.new("RGB", (300, 200), (255, 0, 0))
    batch = preprocess(red, "bgr_scaled", (128, 128))
    assert batch.shape == (1, 128, 128, 3)
    assert np.allclose(batch[0, 0, 0], [-1.0, -1.0, 1.0])  # red lands in the last (R) channel of BGR


def test_rgb_raw_keeps_pixel_values():
    red = Image.new("RGB", (64, 64), (255, 0, 0))
    batch = preprocess(red, "rgb_raw", (160, 160))
    assert batch.shape == (1, 160, 160, 3)
    assert np.allclose(batch[0, 0, 0], [255.0, 0.0, 0.0])


def test_input_format_follows_the_file_type():
    assert input_format_for(Path("models/waste_classifier.h5")) == "bgr_scaled"
    assert input_format_for(Path("models/waste_classifier_mobilenetv2.keras")) == "rgb_raw"


@pytest.fixture(scope="module")
def classifier():
    return load_classifier(ROOT / "models" / "waste_classifier.h5")


def test_bundled_model_recognises_the_glass_sample(classifier):
    model, _, input_format = classifier
    label, confidence, probabilities = predict(model, Image.open(ROOT / "samples" / "glass-bottle.jpg"), input_format)
    assert label == "glass"
    assert confidence > 0.9
    assert probabilities.shape == (len(CLASS_NAMES),)
    assert probabilities.sum() == pytest.approx(1.0, abs=1e-3)


@pytest.mark.slow
def test_held_out_accuracy_matches_the_reported_figure():
    from evaluate import evaluate

    accuracy, y_true, _ = evaluate(model_path=ROOT / "models" / "waste_classifier.h5")
    assert len(y_true) == 1998
    assert accuracy >= 0.86


def test_streamlit_app_starts_with_the_model_loaded():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "app.py"), default_timeout=180).run()
    assert not app.exception
    markup = "\n".join(block.value for block in app.markdown)
    assert "Model Active" in markup
    if not (ROOT / "models" / "waste_classifier_mobilenetv2.keras").exists():
        assert "86.5%" in markup and "Validation Accuracy" in markup
        assert "7,992" in markup and "1,998" in markup
    else:
        assert "86.5%" not in markup


def test_every_class_has_disposal_guidance():
    from impact import IMPACT_DATA

    assert set(IMPACT_DATA) == set(CLASS_NAMES)
    for entry in IMPACT_DATA.values():
        assert {"recyclability", "co2", "bin", "desc", "recommendation", "tip"} <= set(entry)
        assert 0 <= entry["recyclability"] <= 100
