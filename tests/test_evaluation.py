import numpy as np
import pytest

from eurosat_land_use.evaluation import compute_metrics, save_confusion_matrix

CLASSES = ["Forest", "River"]


def test_metrics_of_a_known_result():
    metrics = compute_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), CLASSES)
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["classes"]["River"]["precision"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    low, high = metrics["accuracy_ci95"]
    assert low < 0.75 < high


def test_confusion_matrix_figure_is_written(tmp_path):
    path = tmp_path / "matrix.png"
    save_confusion_matrix([[1, 1], [0, 2]], CLASSES, path)
    assert path.stat().st_size > 0
