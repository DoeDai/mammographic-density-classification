# Mammographic Density Classification

A deep learning project for predicting breast tissue density from digital screening mammograms. The project uses transfer learning to classify mammographic images into four BI-RADS density categories and investigates model performance across patient and imaging subgroups.

The notebook covers the complete experimental workflow, from image preprocessing and model training to held-out test evaluation and interactive feature embedding analysis.

## Dataset

The experiments use a preprocessed subset of the [RSNA Screening Mammography Breast Cancer Detection dataset](https://registry.opendata.aws/rsna-screening-mammography-breast-cancer-detection/), with 29,437 mammographic images and associated metadata. The supplied training, validation and test splits are retained.

| Split | Images |
| --- | ---: |
| Training | 21,204 |
| Validation | 2,368 |
| Test | 5,865 |
| Total | 29,437 |

The four prediction targets are:

| Class | BI-RADS breast density |
| --- | --- |
| A (0) | Almost entirely fatty |
| B (1) | Scattered areas of fibroglandular density |
| C (2) | Heterogeneously dense |
| D (3) | Extremely dense |

## Approach

### Image preprocessing and augmentation

- Isolate the breast region using thresholding and largest-connected-component masking with OpenCV.
- Resize images to 256 × 192 pixels, normalise 16-bit intensities to [0, 1] and replicate the grayscale channel three times for compatibility with ImageNet-pretrained models.
- Apply random horizontal flipping, mild affine transformations and brightness/contrast adjustments during training only.
- Preserve the original validation and test distributions by disabling random augmentation for both splits.

### Model and training

The reported experiment fine-tunes an ImageNet-pretrained EfficientNetV2-S backbone with a custom classification head:

```text
Mammographic image (3 × 256 × 192)
    -> ImageNet normalisation
    -> EfficientNetV2-S feature extractor
    -> 1,280-dimensional feature embedding
    -> Linear (1,280 -> 512)
    -> ReLU
    -> Dropout (0.2)
    -> Linear (512 -> 4)
    -> Class logits / softmax probabilities
```

The implementation also supports ResNet-18 and DenseNet-121 as alternative backbones.

| Training configuration | Value |
| --- | --- |
| Optimiser | AdamW |
| Classification head learning rate | 3 × 10⁻⁴ |
| Backbone learning rate | 1.5 × 10⁻⁵ |
| Weight decay | 5 × 10⁻⁴ |
| Learning rate scheduler | Cosine annealing |
| Loss | Class-weighted cross-entropy |
| Batch size | 64 |
| Maximum epochs | 25 |
| Early stopping patience | 4 epochs |
| Checkpoint selection | Highest validation macro AUROC |
| Random seed | 42 |

Class weights are derived from the inverse fourth root of training class frequencies to address the imbalanced density distribution. A smaller learning rate is used for the pretrained backbone than for the newly initialised classification head.

## Results

The saved notebook records the following results for the selected EfficientNetV2-S checkpoint (`epoch=4-step=1660.ckpt`, using zero-based epoch numbering):

| Metric | Validation | Test |
| --- | ---: | ---: |
| Macro AUROC | **0.9374** | **0.9304** |
| Loss | 0.5567 | 0.5636 |

The per-class test AUROC values, rounded as in the technical report, are:

| Density class | AUROC |
| --- | ---: |
| A | 0.95 |
| B | 0.88 |
| C | 0.92 |
| D | 0.97 |

The extreme density categories were easier to distinguish than the intermediate categories. The training curves show signs of overfitting after the best validation checkpoint, supporting the use of early stopping and validation-based model selection.

### Subgroup performance

The evaluation compares accuracy, macro F1, per-class recall and per-class AUROC across:

- Breast laterality and mammographic view
- Age groups
- Cancer and implant status
- Imaging machine ID

The reported analysis found relatively similar performance across laterality and view, with greater variation in per-class recall across age groups and imaging machines. Unequal subgroup sizes and class imbalance limit the interpretation of these comparisons.

### Feature embedding analysis

The model extracts 1,280-dimensional feature embeddings for the 5,865 test images. Principal Component Analysis (PCA) reduces these embeddings to four components, explaining 37.2% of the total variance. t-SNE is then applied to the PCA representation for two-dimensional visualisation.

The projections suggest a gradual transition between the four density categories, despite the model being trained as a nominal classifier without explicit ordinal supervision. Further inspection explores implant-associated outliers and samples that appear close to other density categories. The notebook includes interactive Plotly visualisations for examining individual examples when the dataset is available locally.

Further plots and discussion are available in the [technical report](technical_report.pdf).

## Technologies

Python, Jupyter Notebook, PyTorch, torchvision, PyTorch Lightning, TorchMetrics, OpenCV, NumPy, pandas, scikit-learn, scikit-image, TensorBoard, Matplotlib, Seaborn and Plotly.

## Repository structure

```text
mammographic-density-classification/
├── mammographic_density_classification.ipynb  # Training and evaluation workflow
├── technical_report.pdf                      # Experimental analysis and findings
└── README.md
```

## Getting started

The notebook was originally run with Python 3.11. A CUDA-capable GPU is recommended for training; the trainer also supports CPU execution.

1. Create a Python environment and install a compatible version of PyTorch and torchvision for your hardware, following the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
2. Install the remaining notebook dependencies:

   ```bash
   python -m pip install jupyter lightning torchmetrics stocaching opencv-python numpy pandas scikit-learn scikit-image tensorboard matplotlib seaborn plotly ipywidgets anywidget
   ```

3. Obtain the preprocessed RSNA dataset used for the experiment, or prepare a compatible dataset with the same metadata and split format. The original RSNA dataset is not directly interchangeable with the preprocessed subset. The notebook expects the following local layout:

   ```text
   data/rsna-small/
   ├── meta.csv
   └── images/
       └── <study_id>/
           └── <image_id>.png
   ```

   The metadata must include `study_id`, `image_id`, `density`, `split`, `laterality`, `view`, `age`, `cancer`, `implant` and `machine_id`. The notebook expects 16-bit grayscale images, density labels A–D and split values `training`, `validation` and `test`.

4. Open `mammographic_density_classification.ipynb`, select the configured Python kernel and run the cells in order. Update `DATA_DIR` if your dataset is stored elsewhere. Training will generate checkpoints, TensorBoard logs, prediction CSV files and feature embeddings in `output/`.

The dataset, trained weights and original dependency lockfile are not included. Results above come from the original recorded experiment; exact reproduction requires the same preprocessed dataset and a compatible software environment.

## Limitations

This project evaluates breast density classification, not cancer diagnosis. The results are based on the supplied dataset splits and have not been externally or clinically validated. The model is intended for research and educational use, not clinical decision-making.

## Authors and acknowledgements

Tony Dai and Zehao Wang. Developed collaboratively as part of the Machine Learning for Imaging module at Imperial College London, using the supplied dataset preparation and notebook scaffold. The original dataset is credited to RSNA and its contributors.
