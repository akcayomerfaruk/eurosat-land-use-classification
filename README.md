# EuroSAT Land Use Classification

[![CI](https://github.com/akcayomerfaruk/eurosat-land-use-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/akcayomerfaruk/eurosat-land-use-classification/actions/workflows/ci.yml)

Classifies 64 × 64 pixel Sentinel-2 satellite images into **10 land use classes** with an EfficientNet-B0 pretrained on ImageNet. The project compares two transfer learning stages, training only the new classification layer and then fine-tuning the last block, on the same 2,700 test images. The trained model is included.

| Annual crop | Forest | Herbaceous vegetation | Highway | Industrial |
| :---: | :---: | :---: | :---: | :---: |
| ![Annual crop](sample_images/AnnualCrop_5.jpg) | ![Forest](sample_images/Forest_1.jpg) | ![Herbaceous vegetation](sample_images/HerbaceousVegetation_4.jpg) | ![Highway](sample_images/Highway_4.jpg) | ![Industrial](sample_images/Industrial_5.jpg) |

| Pasture | Permanent crop | Residential | River | Sea or lake |
| :---: | :---: | :---: | :---: | :---: |
| ![Pasture](sample_images/Pasture_11.jpg) | ![Permanent crop](sample_images/PermanentCrop_26.jpg) | ![Residential](sample_images/Residential_14.jpg) | ![River](sample_images/River_3.jpg) | ![Sea or lake](sample_images/SeaLake_3.jpg) |

The images above are the lowest-numbered test images of each class. The model did not see them during training.

## Results

| Stage | Trainable parameters | Validation loss | Test accuracy | 95% interval | Macro F1 |
| --- | ---: | ---: | ---: | :---: | ---: |
| Frozen backbone | 12,810 | 0.1022 | 95.67% | 94.83–96.37% | 0.9546 |
| **Fine-tuned (selected)** | 1,134,394 | 0.0829 | **96.22%** | 95.43–96.88% | **0.9605** |

The model was selected by validation loss before the test set was used. Fine-tuning gains 0.56 percentage points on the test set (exact McNemar test, p = 0.011). Pasture is the hardest class, with a recall of 89.5%.

![Loss and accuracy of both training stages](docs/figures/training-curves.png)

![Test set confusion matrix](docs/figures/confusion-matrix.png)

The results of each class are in [results/metrics.json](results/metrics.json).

## Getting started

[Python 3.12 or 3.13](https://www.python.org) is required. A GPU is only useful for training.

```bash
git clone https://github.com/akcayomerfaruk/eurosat-land-use-classification.git
cd eurosat-land-use-classification
python -m venv .venv
.venv\Scripts\activate        # Linux and macOS: source .venv/bin/activate
pip install -e ".[dev,notebook]"
```

Classify an image, with no dataset needed:

```bash
eurosat-land-use predict sample_images/Industrial_5.jpg
```

| Command | What it does |
| --- | --- |
| `eurosat-land-use predict <images>` | Classifies one or more images |
| `eurosat-land-use evaluate` | Measures the model on the test set and refreshes the metrics and the figure (downloads the [dataset](data/README.md) if needed) |
| `jupyter lab notebooks` | Opens the training notebook (a GPU is recommended) |
| `pytest` | Runs the tests |
| `ruff check .` | Checks the code style |

Run the commands in the project folder.

## Project structure

```text
├── data/                    Dataset, downloaded on first use
├── docs/                    Methodology and figures
├── models/                  Trained model and class names
├── notebooks/               Data analysis, training and comparison
├── results/                 Metrics written by the evaluate command
├── sample_images/           One test image of each class
├── src/eurosat_land_use/    Data split, prediction, evaluation and command line
└── tests/                   Tests for the data, the model and the metrics
```

## Documentation

- [Methodology](docs/methodology.md): data split, model, training settings, comparison and errors
- [Dataset](data/README.md): download, contents and license

## Limitations

- The images are random splits of one dataset. Neighbouring areas can fall into different splits, so accuracy on new regions, seasons or sensors may be lower.
- Each image gets exactly one class, even if it shows several kinds of land use or none of the ten.
- The score shown by `predict` is a softmax value and is not a calibrated probability.
- Results come from one random seed.

## References

- P. Helber, B. Bischke, A. Dengel and D. Borth, *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, IEEE JSTARS, 2019. [Repository](https://github.com/phelber/EuroSAT)
- M. Tan and Q. V. Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML, 2019.

## License

The code is released under the [MIT License](LICENSE). EuroSAT, including the images in `sample_images/`, is published by its authors under the MIT License. The Copernicus terms of use apply to the Sentinel data.
