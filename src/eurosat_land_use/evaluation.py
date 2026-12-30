"""Test set metrics and the confusion matrix figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import classification_report, confusion_matrix


def compute_metrics(labels: np.ndarray, predicted: np.ndarray, class_names: list[str]) -> dict:
    """Return accuracy with its 95% Wilson interval, macro F1 and per-class results."""
    class_ids = np.arange(len(class_names))
    report = classification_report(
        labels,
        predicted,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    correct = int(np.count_nonzero(labels == predicted))
    interval = binomtest(correct, len(labels)).proportion_ci(0.95, method="wilson")
    return {
        "images": len(labels),
        "correct": correct,
        "accuracy": correct / len(labels),
        "accuracy_ci95": [float(interval.low), float(interval.high)],
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classes": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "images": int(report[name]["support"]),
            }
            for name in class_names
        },
        "confusion_matrix": confusion_matrix(labels, predicted, labels=class_ids).tolist(),
    }


def save_confusion_matrix(matrix: list[list[int]], class_names: list[str], path: Path) -> None:
    """Draw the confusion matrix as percentages of each true class."""
    counts = np.array(matrix)
    shares = 100 * counts / counts.sum(axis=1, keepdims=True)
    ticks = range(len(class_names))

    fig, ax = plt.subplots(figsize=(9, 7.5), layout="constrained")
    image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=100)
    for row in ticks:
        for column in ticks:
            if counts[row, column]:
                color = "white" if shares[row, column] > 50 else "black"
                text = f"{shares[row, column]:.1f}"
                ax.text(column, row, text, ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(ticks, class_names, rotation=45, ha="right")
    ax.set_yticks(ticks, class_names)
    ax.set(title="Test set confusion matrix", xlabel="Predicted class", ylabel="True class")
    fig.colorbar(image, ax=ax, label="Share of the true class (%)", shrink=0.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)
