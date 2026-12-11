import os
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModelForImageClassification

from preprocessing import image_transform, preprocess_photo


BASE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(BASE / "model")))
LOW_CONFIDENCE = 70.0
FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_PIXELS = 20_000_000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForImageClassification.from_pretrained(
    MODEL_DIR, local_files_only=True
).to(device).eval()

labels = {int(index): label for index, label in model.config.id2label.items()}
if set(labels.values()) != {"healthy", "vitiligo"}:
    raise RuntimeError(f"Expected vitiligo model labels, got {labels}")

transform = image_transform(processor)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", device=str(device), classes=list(labels.values()))


@app.post("/predict")
def predict():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify(error="Choose a skin photo first."), 400

    try:
        with Image.open(upload.stream) as photo:
            if photo.format not in FORMATS:
                return jsonify(error="Use a JPG, PNG, or WebP image."), 400
            if photo.width * photo.height > MAX_PIXELS:
                return jsonify(error="Resize the photo to 20 megapixels or less."), 400
            masked, mask_ok = preprocess_photo(photo)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return jsonify(error="This image could not be opened."), 400

    if not mask_ok:
        return jsonify(error="The app could not isolate a skin area in this photo."), 422

    try:
        pixels = transform(masked).unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(pixel_values=pixels).logits
            probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
    except Exception:
        app.logger.exception("Model inference failed")
        return jsonify(error="Prediction failed on the server."), 500

    ranked = sorted(enumerate(probabilities), key=lambda item: item[1], reverse=True)
    results = [
        {"label": labels[index], "confidence": round(score * 100, 2)}
        for index, score in ranked
    ]

    return jsonify(
        prediction=results[0],
        low_confidence=ranked[0][1] * 100 < LOW_CONFIDENCE,
        probabilities=results,
    )


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Choose an image smaller than 10 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)