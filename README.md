# WasteIQ

[![CI](https://github.com/Pratikvatsh/WasteIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/Pratikvatsh/WasteIQ/actions/workflows/ci.yml)

WasteIQ sorts a photo of waste into one of six materials: cardboard, glass, metal, paper, plastic or trash. A Streamlit app shows the prediction and the model's confidence, along with disposal guidance for that material. The bundled MobileNetV2 model trained on 7,992 images and reached **86.5% validation accuracy** on the remaining 1,998.

<p align="center">
  <img src="docs/app.png" width="760" alt="WasteIQ app classifying a photo of a wine bottle as glass with 100% confidence, next to its recyclability score and disposal guidance" />
</p>

## Results

The [evaluation script](scripts/evaluate.py) scores the bundled model on the same validation split used to track training. The original run had no independent test set. In a separate [RealWaste evaluation](#external-evaluation), the same model scored **49.42%** on five shared materials.

| Class | Precision | Recall | F1 | Images |
| --- | ---: | ---: | ---: | ---: |
| Cardboard | 0.929 | 0.881 | 0.905 | 387 |
| Glass | 0.902 | 0.889 | 0.895 | 423 |
| Metal | 0.899 | 0.805 | 0.850 | 277 |
| Paper | 0.840 | 0.902 | 0.870 | 378 |
| Plastic | 0.790 | 0.888 | 0.837 | 412 |
| Trash | 0.845 | 0.678 | 0.752 | 121 |
| Total | | | | 1,998 |

<p align="center">
  <img src="docs/confusion-matrix.png" width="520" alt="Confusion matrix for the 1,998 held-out images" />
</p>

When the model is wrong, its most common answer is plastic, in 97 of the 269 mistakes. Glass and plastic get mixed up in both directions (30 glass images were called plastic and 21 plastic images were called glass), and 26 cardboard images were called paper. Trash is the weakest class. It's also the smallest, with 590 of the 9,990 images, and it's a catch-all for anything that doesn't fit the other five.

<p align="center">
  <img src="docs/training-curves.png" width="760" alt="Training and validation accuracy and loss over 10 epochs" />
</p>

After 10 epochs the model reached 92.8% accuracy on the training images and 86.5% on the validation split, with a validation loss of 0.42.

## How it works

1. The photo is resized to 128×128 pixels, converted to OpenCV's BGR channel order and scaled to the range -1 to 1, the same preprocessing the training notebook used.
2. MobileNetV2, pretrained on ImageNet and frozen, turns the image into a feature vector.
3. A dense layer with 128 units and a six-way softmax picks the material.
4. The app looks up the guidance for that material in `src/impact.py`.

The preprocessing lives in one function in `src/classifier.py`. The app, the command-line tool, the evaluation script and the tests all call it, so they always feed the model the same way it saw images during training.

## Dataset

`data/raw/` holds 9,990 labelled images, one folder per class. The model trained on 7,992 of them (80%) and was validated on the remaining 1,998 (20%).

| Class | Images |
| --- | ---: |
| Cardboard | 1,814 |
| Glass | 2,237 |
| Metal | 1,340 |
| Paper | 1,930 |
| Plastic | 2,079 |
| Trash | 590 |

A [file comparison](https://github.com/Pratikvatsh/WasteIQ/actions/runs/51523985011) matched **2,527 of 9,990** images to [TrashNet](https://github.com/garythung/trashnet) by filename, class and SHA-256. The source and reuse terms of the other 7,463 images are unrecorded. Their presence in the first commit and a filename pattern alone cannot establish ownership or permission to redistribute them.

The [training notebook](notebooks/train_mobilenetv2.ipynb) used an 80/20 split with seed 42. The evaluator reconstructs it using the class order in `src/classifier.py`, case-insensitive filename sorting and `train_test_split` with the same seed. The original split was not saved as a file.

### External evaluation

[The separate evaluation workflow](.github/workflows/external.yml) checks names, classes and SHA-256 digests against the [TrashNet archive](https://github.com/garythung/trashnet/blob/6fa2b878c6c1b4304b91109070ce0edf9279bb31/data/dataset-resized.zip). It also runs the frozen notebook model on [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) by Sam Single, Saeid Iranmanesh and Raad Raad (2023, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

Only cardboard, glass, metal, paper and plastic share direct labels. Predictions of trash count as errors. Food organics, vegetation, textile trash and miscellaneous trash are excluded. The script removes exact matches to model inputs from all 9,990 repository images and repeated external inputs after preprocessing. Similar photos and differently cropped copies can still overlap. Unknown training provenance prevents a guarantee of independence.

The [recorded run](https://github.com/Pratikvatsh/WasteIQ/actions/runs/51523985011) got **1,528 of 3,092 images right (49.42%)**. Of 4,752 photos, 1,660 had no matching label. The exact-input check excluded zero additional images. The original validation score and this result come from different datasets with different class mixes. The model had particular trouble with cardboard in landfill photos, calling 211 of 461 examples paper.

| Actual material | Predicted cardboard | Glass | Metal | Paper | Plastic | Trash | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cardboard | 111 | 11 | 16 | 211 | 39 | 73 | 461 |
| Glass | 14 | 202 | 25 | 50 | 100 | 29 | 420 |
| Metal | 54 | 69 | 431 | 45 | 135 | 56 | 790 |
| Paper | 42 | 9 | 11 | 383 | 17 | 38 | 500 |
| Plastic | 42 | 152 | 93 | 141 | 401 | 92 | 921 |

<details>
<summary>Reproduce the external evaluation</summary>

The workflow logs the SHA-256 checksums of the three inputs. This run used:

```text
5bb0fd6d59ccfd4e33e293425892129fabd2622c53c35842c791d6e17be93081  waste_classifier.h5
0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2  dataset-resized.zip
1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3  realwaste.zip
```

With the two published ZIP files and the app dependencies installed, run the following command.

```bash
python scripts/external_eval.py --trashnet dataset-resized.zip --realwaste realwaste.zip
```

</details>

## Run it

You need Python 3.10 to 3.12. CI uses 3.12.

```bash
git clone https://github.com/Pratikvatsh/WasteIQ.git
cd WasteIQ
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/app.py
```

Streamlit prints a local address, usually http://localhost:8501. The clone is about 300 MB because the dataset is part of the repository.

### Command line

```bash
python src/main.py samples/glass-bottle.jpg
```

```text
Image: samples/glass-bottle.jpg
Model: models/waste_classifier.h5
Prediction: glass
Confidence: 100.00%

Class probabilities:
  glass      100.00%
  plastic      0.00%
  trash        0.00%
  metal        0.00%
  paper        0.00%
  cardboard    0.00%

Disposal:
  Bin: Glass bank or dry recycling
  Recyclability: 85%
  CO2 impact: 0.9 kg per item (rough estimate)
  Rinse bottles and jars, remove lids, and separate broken glass safely.
```

Add `--model path/to/model` to use a different model file.

### Evaluate and test

```bash
pip install -r requirements-dev.txt
python scripts/evaluate.py --model models/waste_classifier.h5
pytest                         # 7 tests, about a minute
pytest -m "not slow"           # skip the full held-out evaluation
```

The tests check preprocessing, a prediction on the glass sample, the held-out accuracy (it must stay at 86% or above), disposal guidance for every class, and a start-up of the Streamlit app with the model loaded. GitHub Actions runs them on every pull request and every push to `main`.

### Retrain

`notebooks/train_mobilenetv2.ipynb` trained the shipped model, `models/waste_classifier.h5`. There's also a training script that adds augmentation, class weights, early stopping and a fine-tuning stage:

```bash
python src/train_model.py --data-dir data/raw --epochs 15 --fine-tune-epochs 5
```

It writes `models/waste_classifier_mobilenetv2.keras`, and the app and the command-line tool use that file in place of the `.h5` model when it exists. The training script uses a different split. The dashboard only shows validation metrics for the bundled `.h5` model. The script's model hasn't been trained or scored for this README.

## Limits

- Three pairs of identical files have conflicting labels in the reconstructed training split. `glass115.jpg` matches `metal91.jpg`, `glass176.jpg` matches `plastic152.jpg`, and `glass389.jpg` matches `plastic332.jpg`. The data is unchanged so the original run can be reproduced.
- The bundled photo `samples/metal-bolt.jpg` shows a metal bolt, and the model calls it plastic with 97% confidence. A score on this dataset doesn't promise the same accuracy on photos that look different from it.
- Trash has the lowest recall (0.68), so about a third of real trash gets labelled as a recyclable material.
- The recyclability and CO2 figures are rough reference values for each material. They don't describe the object in the photo, and disposal rules vary from city to city.

## Project layout

| Path | Contents |
| --- | --- |
| `src/app.py` | Streamlit app |
| `src/classifier.py` | Model loading and preprocessing, shared by the app, CLI, evaluation and tests |
| `src/impact.py` | Disposal guidance and reference figures for each class |
| `src/main.py` | Command-line prediction |
| `src/train_model.py` | Training script with fine-tuning |
| `scripts/evaluate.py` | Rebuilds the held-out split and scores a model |
| `notebooks/train_mobilenetv2.ipynb` | Notebook that trained the shipped model |
| `models/waste_classifier.h5` | Trained model (11 MB) |
| `data/raw/` | Dataset, one folder per class |
| `samples/` | Two example photos |
| `docs/` | Screenshot and charts used in this README |
| `tests/` | pytest suite |

## Credits

The TrashNet images come from Gary Thung and Mindy Yang, "Classification of Trash for Recyclability Status", CS229 project report, Stanford University, 2016 ([github.com/garythung/trashnet](https://github.com/garythung/trashnet)).
