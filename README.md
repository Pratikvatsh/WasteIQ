# WasteIQ

WasteIQ classifies waste images into six material categories and displays disposal guidance through a Streamlit dashboard. It includes a saved CNN model, a command-line predictor, and an optional MobileNetV2 transfer-learning trainer.

![WasteIQ application preview](results/output.png)

## Features

- Upload an image and view the predicted category, confidence, and class probabilities.
- Compare material-specific recyclability and environmental impact reference values.
- Run predictions from the command line.
- Train a MobileNetV2 model with augmentation, class weights, early stopping, and fine-tuning.

The six classes are **cardboard, glass, metal, paper, plastic, and trash**.

## Stack

Python, TensorFlow/Keras, Streamlit, NumPy, Pillow, OpenCV, and Matplotlib.

## Local setup

Python 3.10 is a suitable starting point for the existing project. Use an environment compatible with the TensorFlow version installed on your platform.

```bash
git clone https://github.com/Pratikvatsh/WasteIQ.git
cd WasteIQ
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and start the dashboard from the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run src/app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Command-line prediction

```bash
python src/main.py TEST/test.jpg
python src/main.py TEST/test.jpg --model models/waste_classifier.h5
```

The default CLI model is `models/waste_classifier.h5`. The dashboard prefers `models/waste_classifier_mobilenetv2.keras` when that file exists, and otherwise uses the saved CNN. To use a newly trained model in the CLI, pass its path explicitly.

## Train the optional MobileNetV2 model

The dataset is organized as one subfolder per class under `data/raw/`. Run:

```bash
python src/train_model.py --data-dir data/raw --epochs 15 --fine-tune-epochs 5
```

The trainer uses an 80/20 training/validation split and writes `models/waste_classifier_mobilenetv2.keras`. Training requires more time and memory than running a prediction; pretrained weights may need to download on the first run.

## Repository guide

| Path | Contents |
| --- | --- |
| `src/app.py` | Streamlit dashboard and image prediction |
| `src/main.py` | CLI prediction |
| `src/impact.py` | CLI environmental guidance |
| `src/train_model.py` | MobileNetV2 training and fine-tuning |
| `models/` | Saved classifier |
| `data/raw/` | Class-organized image dataset |
| `notebooks/` | Exploration and training figures |
| `results/` | Screenshots and saved outputs |
| `TEST/` | Example images |

## Interpreting results

Confidence is a model output, not a guarantee of correctness. Environmental figures are fixed reference values associated with predicted materials; they are not measurements of the uploaded object. Real disposal rules vary by location. Existing training plots should not be treated as independently verified test-set performance.

The repository includes images and saved models, so cloning it is larger than cloning a code-only project.
