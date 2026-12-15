# Part B - Image Classification (Flowers)

Classify flower images into 3 classes using Logistic Regression, KNN and K-Means (plus a bonus notebook with a soft-voting ensemble and a logistic regression written from scratch).

## Dataset

- Flowers dataset (Kaggle "flowers recognition"), 3 classes used: dandelion, sunflower, tulip (daisy and rose are not used)
- The dataset has no official split, so the images were divided once into `Training` and `Test` folders (stratified, `random_state=42`) after removing 2 exact duplicates (2769 -> 2767 images). No corrupted files, no conflicting labels
- Images are RGB with different sizes (height 98-441, width 134-1024); each image is center-cropped (80%) and resized to 128x128

| Class | Training folder | Test folder | Total |
|---|---|---|---|
| dandelion | 894 | 158 | 1052 |
| sunflower | 621 | 110 | 731 |
| tulip | 836 | 148 | 984 |

## Split

- Test: the `Test` folder (416 images)
- Train / Validation: the `Training` folder split stratified, `random_state=42` (1936 / 415)
- The training images are augmented 4 times (original, flip, rotation +12 and -12 degrees) -> 7744 training samples. Validation and test images are not augmented
- The test set is used only in notebooks 03 and 04 (final evaluation)

## Features

12,068 hand-crafted features per image (code in `src/features.py`): HOG at two scales, HSV colour histograms (4x4 grid + global), HSV mean/std, LBP texture histogram, and colour statistics of the flower region (Otsu mask on saturation). Features are standardized with `StandardScaler` fitted on the training set only.

## Models and hyperparameters (chosen on the validation set)

| Model | Tried | Final |
|---|---|---|
| Logistic Regression | C = 0.0001, 0.0002, 0.0005, 0.001 | C = 0.0001 |
| KNN (PCA -> LDA -> KNN) | PCA = 100, 200, 400; k = 5, 11, 21, 41, 81; weights = uniform, distance | PCA = 400, k = 11, uniform |
| K-Means | PCA = 100, 3 clusters, clusters named by majority training label | PCA = 100, 3 clusters |

When several settings gave the same validation accuracy, the first one tried was kept.

## Results on the test set (416 images)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.798 | 0.796 |
| KNN | 0.764 | 0.761 |
| K-Means (after cluster mapping) | 0.488 | 0.474 |

K-Means silhouette score: 0.068 (train), 0.070 (test). The most frequent mistake of Logistic Regression and KNN is dandelion predicted as sunflower.

Bonus (`04_Bonus.ipynb`, fixed hyperparameters): Logistic Regression 0.817, KNN 0.772, Gradient Boosting 0.745, Soft Voting of the three 0.810, Logistic Regression from scratch (NumPy) 0.803. On this split the soft-voting ensemble is not better than Logistic Regression alone.

## Folder structure

```
data/raw/Training/        one folder per class
data/raw/Test/            one folder per class
data/processed/           features.npz (created by notebook 1) and split.csv
models/                   logreg_model, knn_model, kmeans_model, config (.joblib)
notebooks/                01 to 04
outputs/figures/          plots saved by the notebooks
outputs/                  final_choices.csv, test_results.csv, bonus_results.csv
src/features.py           feature extraction (written by notebook 1, used by all notebooks and the GUI)
```

## How to run

```
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in `notebooks/` in order (Run All in each one):

1. `01_Data_and_Preprocessing.ipynb` (about 2 minutes, creates `data/processed/features.npz`, about 400 MB)
2. `02_Training_and_Tuning.ipynb`
3. `03_Evaluation.ipynb`
4. `04_Bonus.ipynb` (optional)

`features.npz` is not included in the zip because of its size; notebook 1 recreates it.

The trained models are saved in `models/`. Each one is a scikit-learn `Pipeline` that starts from the raw 12,068 features. The GUI should load them with `joblib.load` and use the three functions at the end of notebook 3 (`preprocess_image`, `get_features`, `predict_image`); `get_features` needs `src/features.py`. K-Means returns a cluster number, which is converted to a class name with `config["kmeans_mapping"]`. Nothing is retrained in the GUI.
