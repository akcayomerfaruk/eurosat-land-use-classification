# Methodology

## Data

All 27,000 images are 64 × 64 pixel RGB files. They are split into training (21,600), validation (2,700) and test (2,700) sets. Class ratios are preserved and the random seed is 42. Classes have between 2,000 and 3,000 images, so macro F1, which weights every class equally, is reported next to accuracy.

## Model

| Step | Output shape |
| --- | --- |
| RGB image | 64 × 64 × 3 |
| Bilinear resizing | 224 × 224 × 3 |
| EfficientNet-B0, pretrained on ImageNet | 7 × 7 × 1280 |
| Global average pooling | 1280 |
| Dense layer (logits) | 10 |

Resizing and normalization are part of the saved model, so it takes the original pixel values.

## Training

| Setting | Stage 1: frozen backbone | Stage 2: fine-tuning |
| --- | --- | --- |
| Trained layers | Dense layer | Dense layer, `block7a` and `top_conv` |
| Trainable parameters | 12,810 | 1,134,394 |
| Learning rate (Adam) | 0.001 | 0.00001 |
| Selected epoch | 8 of 10 | 10 of 10 |

Both stages use batches of 32 and sparse categorical cross-entropy. Training stops after three epochs without a validation loss improvement of more than 0.001, and the best weights are restored. Fine-tuning starts from the weights selected in stage 1. Batch normalization layers stay frozen.

![Loss and accuracy of both training stages](figures/training-curves.png)

The large markers show the selected epochs. The best epoch of stage 2 was the last one allowed, so longer fine-tuning might improve the result further.

The published model was trained on a Tesla T4 GPU in Google Colab with TensorFlow 2.22.0 and Keras 3.15.1. Training it a second time with the same seed gave the same test results.

## Comparison

The model with the lower validation loss is selected before the test set is used. The accuracy intervals are 95% Wilson intervals.

Both stages are compared on the same test images:

| | Fine-tuned correct | Fine-tuned wrong |
| --- | ---: | ---: |
| **Frozen correct** | 2,575 | 8 |
| **Frozen wrong** | 23 | 94 |

The exact McNemar test on the 31 images that only one stage classified correctly gives p = 0.011.

## Errors

The most frequent mistakes of the selected model:

| True class | Predicted class | Images |
| --- | --- | ---: |
| PermanentCrop | HerbaceousVegetation | 10 |
| AnnualCrop | PermanentCrop | 8 |
| Pasture | AnnualCrop | 8 |
| River | Highway | 7 |
| Pasture | HerbaceousVegetation | 6 |

Most of them are between vegetation classes with similar colours and textures. Rivers and highways are confused because both can appear as long, narrow lines.

## Notebook and package

The notebook contains the data analysis, both training stages and the comparison. Training is only done there, and it saves the selected model to `models/`. The package in `src/eurosat_land_use` uses the same split to measure that model again and to classify new images.
