"""Downloading, splitting and reading the EuroSAT RGB images."""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

ARCHIVE_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
IMAGE_SHAPE = (64, 64, 3)
IMAGE_COUNT = 27_000
BATCH_SIZE = 32
SEED = 42


def prepare_dataset(data_dir: Path) -> Path:
    """Return the image folder, downloading and extracting the archive on first use."""
    image_dir = data_dir / "EuroSAT_RGB"
    archive_path = data_dir / "EuroSAT_RGB.zip"
    if not image_dir.is_dir():
        if not archive_path.is_file():
            print(f"Downloading EuroSAT (about 90 MB) to {archive_path}")
            data_dir.mkdir(parents=True, exist_ok=True)
            partial_path = archive_path.with_suffix(".part")
            urlretrieve(ARCHIVE_URL, partial_path)
            partial_path.rename(archive_path)
        with ZipFile(archive_path) as archive:
            archive.extractall(data_dir)
    return image_dir


def list_images(image_dir: Path, class_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return image paths and class ids, ordered by class and file name."""
    samples = [
        (str(path), class_id)
        for class_id, class_name in enumerate(class_names)
        for path in sorted((image_dir / class_name).glob("*.jpg"))
    ]
    paths = np.array([path for path, _ in samples])
    labels = np.array([class_id for _, class_id in samples], dtype=np.int32)
    return paths, labels


def split_indices(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the train, validation and test indices used during training (80/10/10)."""
    train, remaining = train_test_split(
        np.arange(len(labels)), test_size=0.20, stratify=labels, random_state=SEED
    )
    validation, test = train_test_split(
        remaining, test_size=0.50, stratify=labels[remaining], random_state=SEED
    )
    return train, validation, test


def _read_image(path: tf.Tensor) -> tf.Tensor:
    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.ensure_shape(image, IMAGE_SHAPE)


def create_batches(paths: np.ndarray) -> tf.data.Dataset:
    """Read the images in order, in batches."""
    dataset = tf.data.Dataset.from_tensor_slices(paths)
    dataset = dataset.map(_read_image, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
