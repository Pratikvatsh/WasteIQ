# Smart Waste Management CNN

This project classifies waste images into six categories and provides basic environmental impact guidance for each prediction.

## Categories

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

## Run the Streamlit UI

Use the Python environment that has TensorFlow installed. On this machine, the system Python 3.10 can load TensorFlow, while the local `.venv` currently does not include it.

```powershell
streamlit run src/app.py
```

If you want to use the local virtual environment, install the dependencies first:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run src/app.py
```

## Run a CLI Prediction

```powershell
python src/main.py src/test.jpg
```

You can also pass a different model:

```powershell
python src/main.py path\to\image.jpg --model models\waste_classifier.h5
```

## Train the Improved Model

The existing saved model is a small custom CNN. The project now includes an optional MobileNetV2 transfer-learning trainer with augmentation, label smoothing, early stopping, learning-rate scheduling, and class weights for the imbalanced dataset.

```powershell
python src/train_model.py --data-dir data/raw --epochs 15 --fine-tune-epochs 5
```

The improved model is saved to:

```text
models/waste_classifier_mobilenetv2.keras
```

The UI will prefer that improved model when it exists, then fall back to `models/waste_classifier.h5`.
