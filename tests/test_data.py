from zipfile import ZipFile

import numpy as np
from PIL import Image

from eurosat_land_use import data
from eurosat_land_use.data import create_batches, list_images, prepare_dataset, split_indices

CLASSES = ["Forest", "River"]


def _write_images(image_dir, count=3):
    for class_name in CLASSES:
        (image_dir / class_name).mkdir(parents=True)
        for number in range(1, count + 1):
            image = Image.new("RGB", (64, 64), (number * 20, 90, 60))
            image.save(image_dir / class_name / f"{class_name}_{number}.jpg")


def test_images_are_listed_by_class(tmp_path):
    _write_images(tmp_path)
    paths, labels = list_images(tmp_path, CLASSES)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert paths[0].endswith("Forest_1.jpg")


def test_batches_keep_shape_and_order(tmp_path):
    _write_images(tmp_path)
    paths, _ = list_images(tmp_path, CLASSES)
    batch = next(iter(create_batches(paths))).numpy()
    assert batch.shape == (6, 64, 64, 3)
    assert batch.dtype == np.uint8
    assert batch[0].mean() < batch[2].mean()


def test_split_is_stratified_complete_and_repeatable():
    labels = np.repeat([0, 1], [200, 100])
    train, validation, test = split_indices(labels)
    assert (len(train), len(validation), len(test)) == (240, 30, 30)
    assert sorted(np.concatenate([train, validation, test])) == list(range(300))
    assert np.bincount(labels[test]).tolist() == [20, 10]
    assert np.array_equal(test, split_indices(labels)[2])


def test_archive_is_extracted_on_first_use(tmp_path):
    with ZipFile(tmp_path / "EuroSAT_RGB.zip", "w") as archive:
        archive.writestr("EuroSAT_RGB/Forest/Forest_1.jpg", b"")
    assert (prepare_dataset(tmp_path) / "Forest" / "Forest_1.jpg").is_file()


def test_missing_archive_is_downloaded(tmp_path, monkeypatch):
    def fake_download(url, path):
        assert url == data.ARCHIVE_URL
        with ZipFile(path, "w") as archive:
            archive.writestr("EuroSAT_RGB/River/River_1.jpg", b"")

    monkeypatch.setattr(data, "urlretrieve", fake_download)
    assert (prepare_dataset(tmp_path / "data") / "River" / "River_1.jpg").is_file()
    assert not list((tmp_path / "data").glob("*.part"))
