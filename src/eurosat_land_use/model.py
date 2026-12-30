"""Loading the trained model and classifying single images."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from eurosat_land_use.data import IMAGE_SHAPE

MODEL_FILE = "efficientnetb0_eurosat.keras"
CLASS_FILE = "class_names.json"


def load_model(model_dir: Path) -> tuple[tf.keras.Model, list[str]]:
    """Return the model and the class names in the order of its outputs."""
    model = tf.keras.models.load_model(model_dir / MODEL_FILE, compile=False)
    class_names = json.loads((model_dir / CLASS_FILE).read_text(encoding="utf-8"))
    return model, class_names


def read_image(path: Path) -> np.ndarray:
    """Return any image as a 64 x 64 RGB array; the model does the remaining scaling."""
    height, width, _ = IMAGE_SHAPE
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def predict_image(
    model: tf.keras.Model, class_names: list[str], path: Path
) -> list[tuple[str, float]]:
    """Return every class with its softmax score, highest first."""
    logits = model.predict(read_image(path)[np.newaxis, ...], verbose=0)[0]
    scores = tf.nn.softmax(logits).numpy()
    return [(class_names[index], float(scores[index])) for index in np.argsort(-scores)]
