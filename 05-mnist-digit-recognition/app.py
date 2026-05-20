import io
import os
from typing import cast

from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
from PIL import Image, ImageChops, UnidentifiedImageError
import torch

from mnist_capture_utils import THRESHOLD_CANDIDATES, normalize, prepare_mnist_like_image
from train_mnist import MODEL_PATH, SimpleCNN

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

MODEL_LOAD_ERROR = None


@app.route("/")
def index():
    return "Flask server is running!"


def load_mnist_model():
    model = SimpleCNN()
    if not MODEL_PATH.exists():
        return model, "MNIST model not found. Please train it first."

    try:
        state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        print("MNIST model loaded.")
        return model, None
    except Exception as exc:
        return model, f"Failed to load MNIST model: {exc}"


mnist_model, MODEL_LOAD_ERROR = load_mnist_model()

mnist_model.eval()

TTA_SHIFTS = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, 1),
)


def canvas_to_normalized_tensor(canvas):
    tensor = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).unsqueeze(0)
    return normalize(tensor)


def predict_probabilities_with_tta(prepared_canvas):
    probability_samples = []

    with torch.no_grad():
        for shift_x, shift_y in TTA_SHIFTS:
            shifted_canvas = ImageChops.offset(prepared_canvas, shift_x, shift_y)
            shifted_pixels = np.asarray(shifted_canvas, dtype=np.uint8).copy()

            if shift_y > 0:
                shifted_pixels[:shift_y, :] = 0
            elif shift_y < 0:
                shifted_pixels[shift_y:, :] = 0

            if shift_x > 0:
                shifted_pixels[:, :shift_x] = 0
            elif shift_x < 0:
                shifted_pixels[:, shift_x:] = 0

            input_tensor = canvas_to_normalized_tensor(Image.fromarray(shifted_pixels))
            output = mnist_model(input_tensor.unsqueeze(0))
            probabilities = torch.softmax(output, dim=1)[0]
            probability_samples.append(probabilities)

    if not probability_samples:
        raise RuntimeError("No TTA predictions were generated.")

    stacked_probabilities = torch.stack(probability_samples)
    return stacked_probabilities.mean(dim=0)


def predict_with_tta(image):
    best_probabilities = None
    best_confidence = float("-inf")

    for pixel_threshold in THRESHOLD_CANDIDATES:
        prepared_canvas = prepare_mnist_like_image(image, pixel_threshold=pixel_threshold)
        averaged_probabilities = predict_probabilities_with_tta(prepared_canvas)
        prediction = int(cast(int, torch.argmax(averaged_probabilities).item()))
        confidence = averaged_probabilities[prediction].item() * 100

        if confidence > best_confidence:
            best_confidence = confidence
            best_probabilities = averaged_probabilities

    if best_probabilities is None:
        raise RuntimeError("No threshold candidates produced a prediction.")

    averaged_probabilities = best_probabilities
    prediction = int(cast(int, torch.argmax(averaged_probabilities).item()))
    confidence = averaged_probabilities[prediction].item() * 100
    return prediction, confidence


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file") or request.files.get("data")
    raw_bytes = request.get_data(cache=False)

    if file is None and not raw_bytes:
        return (
            jsonify(
                {
                    "error": (
                        "No image was provided. Upload form-data field 'file' "
                        "or send raw image bytes in the request body."
                    )
                }
            ),
            400,
        )

    if file is not None and file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if MODEL_LOAD_ERROR is not None:
        return jsonify({"error": MODEL_LOAD_ERROR}), 503

    try:
        img_bytes = file.read() if file is not None else raw_bytes
        if not img_bytes:
            return jsonify({"error": "Uploaded image is empty."}), 400
        with Image.open(io.BytesIO(img_bytes)) as img:
            prediction, confidence = predict_with_tta(img)

        return jsonify({"digit": prediction, "confidence": confidence})

    except UnidentifiedImageError:
        return jsonify({"error": "Uploaded payload is not a valid image."}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
