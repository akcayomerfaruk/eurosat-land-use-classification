import pytest
from conftest import ROOT
from PIL import Image

from eurosat_land_use.cli import main
from eurosat_land_use.model import predict_image, read_image

SAMPLES = sorted((ROOT / "sample_images").glob("*.jpg"))


def test_model_matches_the_class_list(trained):
    model, class_names = trained
    assert model.input_shape == (None, 64, 64, 3)
    assert model.output_shape == (None, len(class_names)) == (None, 10)


def test_there_is_a_sample_for_every_class(trained):
    assert [path.stem.split("_")[0] for path in SAMPLES] == trained[1]


def test_unseen_sample_images_are_classified(trained):
    rankings = {path: predict_image(*trained, path) for path in SAMPLES}
    correct = [path for path, ranking in rankings.items() if ranking[0][0] in path.stem]
    assert len(correct) >= 9  # the samples come from the test set, so one mistake is allowed
    for ranking in rankings.values():
        assert sum(score for _, score in ranking) == pytest.approx(1, abs=1e-4)


def test_other_sizes_and_modes_are_converted(tmp_path):
    path = tmp_path / "grey.png"
    Image.new("L", (200, 120)).save(path)
    assert read_image(path).shape == (64, 64, 3)


def test_predict_command_prints_the_class(capsys):
    main(["--models", str(ROOT / "models"), "predict", str(ROOT / "sample_images/Forest_1.jpg")])
    assert capsys.readouterr().out.startswith("Forest_1.jpg: Forest (")
