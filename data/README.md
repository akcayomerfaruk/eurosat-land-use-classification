# Dataset

[EuroSAT](https://github.com/phelber/EuroSAT) contains 27,000 labelled Sentinel-2 images. This project uses the RGB version, in which every image is 64 × 64 pixels.

The images are not stored in this repository. On first use, the `evaluate` command and the notebook download `EuroSAT_RGB.zip` (about 90 MB) from [Zenodo](https://zenodo.org/records/7711810) and extract it to `data/EuroSAT_RGB/`. If you already have the archive, put it in this folder to skip the download.

| Class | Images | Class | Images |
| --- | ---: | --- | ---: |
| AnnualCrop | 3,000 | Pasture | 2,000 |
| Forest | 3,000 | PermanentCrop | 2,500 |
| HerbaceousVegetation | 3,000 | Residential | 3,000 |
| Highway | 2,500 | River | 2,500 |
| Industrial | 2,500 | SeaLake | 3,000 |

EuroSAT is published under the MIT License. The Copernicus terms of use apply to the Sentinel data.
