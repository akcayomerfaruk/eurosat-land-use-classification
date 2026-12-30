"""Command line entry point."""

import argparse
import json
from pathlib import Path

from eurosat_land_use import data, evaluation
from eurosat_land_use.model import load_model, predict_image


def _evaluate(args: argparse.Namespace) -> None:
    image_dir = data.prepare_dataset(args.data)
    model, class_names = load_model(args.models)
    paths, labels = data.list_images(image_dir, class_names)
    if len(paths) != data.IMAGE_COUNT:
        raise ValueError(f"Expected {data.IMAGE_COUNT} images in {image_dir}, found {len(paths)}.")

    _, _, test = data.split_indices(labels)
    logits = model.predict(data.create_batches(paths[test]), verbose=0)
    metrics = evaluation.compute_metrics(labels[test], logits.argmax(axis=1), class_names)

    args.results.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    (args.results / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    evaluation.save_confusion_matrix(
        metrics["confusion_matrix"], class_names, args.figures / "confusion-matrix.png"
    )
    low, high = metrics["accuracy_ci95"]
    print(f"Accuracy  {metrics['accuracy']:.2%} (95% CI {low:.2%} to {high:.2%})")
    print(f"Macro F1  {metrics['macro_f1']:.4f}")


def _predict(args: argparse.Namespace) -> None:
    model, class_names = load_model(args.models)
    for path in args.images:
        name, score = predict_image(model, class_names, path)[0]
        print(f"{path.name}: {name} ({score:.1%})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="eurosat-land-use", description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    commands = parser.add_subparsers(required=True)

    evaluate = commands.add_parser("evaluate", help="measure the model on the test set")
    evaluate.add_argument("--data", type=Path, default=Path("data"))
    evaluate.add_argument("--results", type=Path, default=Path("results"))
    evaluate.add_argument("--figures", type=Path, default=Path("docs/figures"))
    evaluate.set_defaults(run=_evaluate)

    predict = commands.add_parser("predict", help="classify one or more images")
    predict.add_argument("images", type=Path, nargs="+")
    predict.set_defaults(run=_predict)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
