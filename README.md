# HAM10000 Skin Lesion Classification

This project implements a complete Computer Vision pipeline for seven-class dermoscopic skin lesion classification on HAM10000. It compares a classical HOG + SVM baseline with a fine-tuned ResNet18 model and includes evaluation artifacts, a technical report, trained weights, and a Streamlit demo.

The application is a research prototype only. It is not intended for medical diagnosis.

## Objective

Given a dermoscopic image, predict one HAM10000 class.

Class legend:

| Abbreviation | Full diagnosis |
| --- | --- |
| `akiec` | Actinic keratoses / intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesion |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevus |
| `vasc` | Vascular lesion |

## Method

The project compares a classical handcrafted-feature baseline with a transfer-learning CNN on the same group-aware split.

| Stage | Implementation |
| --- | --- |
| Data preparation | HAM10000 metadata loading, image-path validation, `lesion_id`-aware split, resize to `224 x 224`. |
| Classical representation | Grayscale conversion, CLAHE, HOG descriptors. |
| Deep representation | ImageNet-pretrained ResNet18 convolutional features. |
| Classical model | `StandardScaler` + class-weighted linear SVM. |
| Deep model | ResNet18 with the final fully connected layer replaced by a seven-class head. |
| Imbalance handling | SVM class weights; ResNet18 class-balanced replacement sampler. |
| Evaluation | Accuracy, balanced accuracy, macro/weighted F1, macro OvR ROC-AUC, confusion matrix, off-diagonal confusion heatmap, per-class report, misclassified examples. |

ResNet18 is used because it is compact, well understood, and fast enough to train locally while still learning hierarchical visual features that HOG cannot represent.

## Dataset Handling

HAM10000 can contain multiple images of the same lesion. To avoid optimistic evaluation, the split step uses `lesion_id` when available:

- all images from the same `lesion_id` stay in the same split;
- the group-level split is stratified by diagnosis when possible;
- the saved split can be checked by grouping `outputs/metrics/splits.csv` by `lesion_id` and verifying that each group appears in one split only.

The current saved split has 0 lesion groups shared across train, validation, and test out of 7470 lesion groups.

Default split proportions:

| Split | Ratio |
| --- | --- |
| train | 70% |
| validation | 15% |
| test | 15% |

## Dataset License and Citation

The full HAM10000 / ISIC 2018 dataset is not included in this repository. A small `samples/` folder contains one demo image per class so that the Streamlit app can be tested after cloning. Download the full dataset from the official ISIC source and place it under `data/raw/` as described in `data/README.md` if you want to retrain or re-evaluate the models.

The ISIC 2018 training data is distributed under a CC-BY-NC license. Respect the non-commercial terms and cite the dataset when reusing this project:

- Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data 5, 180161, doi:10.1038/sdata.2018.161 (2018).
- Codella, N. et al. Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC). arXiv:1902.03368.

The project code is released under the license in `LICENSE`; that license does not apply to HAM10000 images, metadata, or pretrained third-party assets.

## Evaluation

The main metrics are designed for an imbalanced seven-class dataset:

- `macro F1`: gives equal weight to every diagnosis class;
- `balanced accuracy`: averages recall across classes;
- `macro OvR ROC-AUC`: measures one-vs-rest ranking quality when probabilities are available;
- confusion matrix: shows which diagnoses are confused;
- per-class classification report: highlights minority-class failures.

Plain accuracy is reported, but it is not the primary metric because `nv` dominates the dataset.

## Interpretability

Grad-CAM is available for the CNN path. It highlights image regions that influenced the selected class score. It should be read as a visual sanity check, not as a medical explanation and not as proof that the model recognized clinical criteria.

In the Streamlit app, select `ResNet18` and choose a sample or upload an image. The Grad-CAM overlay appears below the displayed image.

The technical analysis also uses off-diagonal confusion heatmaps. These figures remove correct predictions from the confusion matrix and normalize each row by the true class, making it easier to see which diagnoses are most often confused relative to their support.

## Streamlit App

The app is intentionally minimal:

- choose one model: ResNet18 or HOG + linear SVM;
- select a curated sample or upload an image;
- read available HAM10000 metadata as case context only;
- inspect predicted class, confidence, and top-3 class probabilities;
- view compact test-set evidence for the selected model.

## Project Structure

```text
HAM10000-Skin-Lesion-Classification/
├── app/
│   └── streamlit_app.py
├── config.yaml
├── data/
│   ├── README.md
│   └── raw/
├── docs/
│   ├── README.md
│   └── technical_analysis.pdf
├── models/
├── outputs/
│   ├── figures/
│   ├── metrics/
│   └── predictions/
├── samples/
├── main.py
├── predict.py
└── src/
```

## Setup

Clone the repository and enter the project folder:

```powershell
git clone https://github.com/LineaR93/HAM10000-Skin-Lesion-Classification.git
cd HAM10000-Skin-Lesion-Classification
```

Create and activate a Python environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The final trained HOG + SVM and ResNet18 model files are included under `models/`, and seven demo images are included under `samples/`, so the app can be launched after installing the environment.

Place the HAM10000 files under `data/raw/` as described in `data/README.md` if you want to reproduce the full training or evaluation pipeline.

Launch the app:

```powershell
streamlit run app/streamlit_app.py
```

With the included Streamlit configuration, the app is served at `http://localhost:8502`.

Without `data/raw/`, the Streamlit sample selector and image upload mode still work. Full training and full test-set evaluation require the HAM10000 image folders.

If model files are missing or you want to reproduce them, run the training and evaluation commands below.

## Reproducibility

Reproducibility is handled through fixed configuration, saved split files, and explicit artifacts:

- `config.yaml` records the task, labels, split policy, model choices, training defaults, and selected metric.
- `requirements.txt` defines the Python environment.
- `src/utils.py` sets seed `42` for Python, NumPy, and PyTorch where available.
- `outputs/metrics/splits.csv` stores the train/validation/test assignment written by `src/data.py`.
- `models/` stores the trained HOG + SVM model and the selected ResNet18 checkpoint.
- `outputs/metrics/` and `outputs/figures/` store the final evaluation evidence.

GPU training can still have small numerical variation across hardware and library versions, but the split, configuration, checkpoint-selection rule, and saved metrics make the run auditable.

Check split leakage:

```powershell
python -c "import pandas as pd; df=pd.read_csv('outputs/metrics/splits.csv'); g=df.groupby('lesion_id')['split'].nunique(); print((g > 1).sum(), 'shared lesion groups out of', g.size)"
```

## Commands

Run each step explicitly from the project root.

Run the complete reproducibility pipeline:

```powershell
python main.py
```

Prepare the split:

```powershell
python src/data.py
```

Train the classical baseline:

```powershell
python src/train_hog_svm.py
```

Train ResNet18:

```powershell
python src/train_resnet.py
```

Evaluate both models:

```powershell
python src/evaluate.py
```

Run a single-image prediction:

```powershell
python predict.py samples/ISIC_0024310.jpg
```

Launch the demo:

```powershell
streamlit run app/streamlit_app.py
```

## Main Artifacts

| Artifact | Path |
| --- | --- |
| Configuration summary | `config.yaml` |
| Technical report | `docs/technical_analysis.pdf` |
| Split file | `outputs/metrics/splits.csv` |
| Split leakage check | `outputs/metrics/split_leakage_audit.json` |
| HOG + SVM model | `models/hog_svm_7class.joblib` |
| ResNet18 checkpoint | `models/resnet18_ham10000_7class.pth` |
| HOG test metrics | `outputs/metrics/hog_svm_7class_test_metrics.json` |
| ResNet test metrics | `outputs/metrics/resnet18_7class_test_metrics.json` |
| Model comparison | `outputs/metrics/model_comparison_7class.csv` |
| Demo sample images | `samples/` |
| ResNet confusion heatmap | `outputs/figures/resnet18_7class_confusion_error_heatmap.png` |
| HOG confusion heatmap | `outputs/figures/hog_svm_7class_confusion_error_heatmap.png` |

The two final trained model files are included in `models/` so that the Streamlit demo can run after dependency installation. The full HAM10000 dataset remains excluded from Git.

Current group-aware seven-class test results:

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Macro OvR AUC |
| --- | --- | --- | --- | --- | --- |
| HOG + linear SVM | 53.5% | 25.6% | 22.8% | 56.4% | 59.0% |
| ResNet18 | 80.9% | 68.0% | 69.1% | 80.8% | 93.9% |

The ResNet18 checkpoint is the selected model. It clearly outperforms the HOG + SVM baseline on macro F1, balanced accuracy, and AUC.

The main remaining weakness is still class-level reliability. On the test split, `mel` reaches 47.0% recall, 49.4% precision, and 48.1% F1. This means melanoma remains the most important failure mode: many melanoma cases are still confused with visually similar classes, especially `nv`.

## Limitations

- HAM10000 is strongly imbalanced, especially toward `nv`.
- Some labels are visually similar, so macro metrics are more informative than accuracy.
- Group-aware splitting reduces leakage risk, but it can make validation and test composition less perfectly stratified.
- The output probabilities are not calibrated for clinical confidence.
- Grad-CAM shows spatial influence, not causal medical reasoning.

## Ethical Considerations

This system is a research prototype, not a diagnostic tool. It must not be used to diagnose, triage, treat, or reassure patients. HAM10000 is a public dataset with class imbalance and possible acquisition bias; the output scores are not calibrated for clinical decision-making; uploaded medical images should be handled as sensitive data.

## Future Work

- Probability calibration with temperature scaling, Platt scaling, or isotonic regression.
- Focal loss or class-balanced loss variants benchmarked under the same group-aware split.
- More robust augmentation and hair/artifact preprocessing.
- External validation on a separate dermoscopy dataset.
- Lightweight deployment through quantization after model validation.
