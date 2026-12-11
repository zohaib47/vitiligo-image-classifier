# Skin Transformer

Flask application for binary skin image classification (`healthy` or `vitiligo`) using a fine-tuned DeiT vision transformer.

## Requirements

- Python 3.10+
- A trained model in `model/`
- NVIDIA GPU optional; PyTorch uses CUDA automatically when available

## Project structure

```text
skin-transformer/
├── app.py                  # Flask web app and API
├── train.py                # Model training and validation
├── preprocessing.py        # Shared image preprocessing
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Upload and results page
└── model/                  # Trained weights and processor configuration
```

## Setup

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the saved Hugging Face model files in `model/`:

```text
model/
├── config.json
├── preprocessor_config.json
└── model.safetensors
```

The directory can contain either a `.safetensors` or PyTorch `.bin` weights file.

## Run

```powershell
python app.py
```

Open `http://127.0.0.1:5000`.

## Training

Use KaggleHub to download the dataset:

```powershell
python train.py
```

Or use a local ImageFolder dataset:

```powershell
python train.py --dataset "C:\path\to\dataset" --epochs 5 --batch-size 8 --output model
```

The local dataset must have this structure:

```text
dataset/
├── healthy/
└── vitiligo/
```

## API

| Route | Method | Description |
|---|---|---|
| `/` | `GET` | Web interface |
| `/health` | `GET` | Server status and model classes |
| `/predict` | `POST` | Accepts a multipart image field named `image` |

Example request:

```powershell
curl.exe -F "image=@C:\path\to\photo.jpg" http://127.0.0.1:5000/predict
```

Accepted formats are JPG, PNG, and WebP. Uploads are limited to 10 MB and 20 megapixels.

## Project Structure

```text
app.py             Flask routes and inference
train.py           Dataset preparation and model training
preprocessing.py   Skin masking and image transforms
templates/index.html
requirements.txt
```
