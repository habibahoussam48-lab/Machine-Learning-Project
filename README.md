# Machine Learning Project

Three machine learning tasks and one Streamlit GUI.

| Part | Task | Dataset | Models |
|---|---|---|---|
| A | Bike rental prediction (regression) | [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | Linear Regression, KNN |
| B | Flower classification (dandelion, sunflower, tulip) | [Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) | Logistic Regression, KNN, K-Means |
| C | SMS spam detection | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | Logistic Regression, Linear SVM, ensembles |

## Folder structure

```
Gui/ml_dashboard.py       Streamlit app
part_a_numerical/         data, models, notebooks
part_b_flowers/           models, notebooks, outputs, src
part_c_text/              data, models, notebooks
requirements.txt
README.md
```

## Setup and run

Run these commands from the project folder:

```
pip install -r requirements.txt
streamlit run Gui/ml_dashboard.py
```

The first text prediction with Logistic Regression, Linear SVM or Best model needs an internet connection to download the NLTK data.

## Notebooks

Start `jupyter notebook` and run the notebooks of each part in numerical order.

- Part A and Part C include their data.
- Part B does not include the images. Download the dataset and arrange it as `part_b_flowers/data/raw/Training/<class>/` and `part_b_flowers/data/raw/Test/<class>/`. See `part_b_flowers/README.md`.

Running the notebooks overwrites the saved models they create.

## Test results

| Part | Model | Result |
|---|---|---|
| A | Linear Regression | MAE 97.65, RMSE 133.35, R² 0.6157 |
| A | KNN (k = 3) | MAE 101.52, RMSE 146.00, R² 0.5393 |
| B | Logistic Regression | Accuracy 79.81% |
| B | KNN | Accuracy 76.44% |
| B | K-Means | Accuracy 48.80% |
| C | Logistic Regression | Accuracy 98.71%, spam F1 94.68% |
| C | Linear SVM | Accuracy 98.71%, spam F1 94.74% |
| C | Stacking (bonus) | Accuracy 98.84%, spam F1 95.29% |

## Model files used by the GUI

| Tab | Files |
|---|---|
| Numerical | `preprocessor.pkl`, `linear_regression.pkl`, `knn_regressor.pkl` |
| Image | `member3_logistic_regression_bundle.joblib`, `member4_knn_bundle.joblib`, `member4_kmeans_bundle*.joblib` |
| Text | `tfidf_vectorizer.joblib`, `logistic_regression.joblib`, `linear_svm.joblib`, `ensemble_voting.joblib` |

## Notes

- The Part B results above come from the notebooks. The GUI image models are separate files with different settings (for example, KNN uses k = 81).
- "Best model" in the text tab uses `linear_svm.joblib`.
- The original preprocessing module of `ensemble_voting.joblib` is not included. The GUI substitutes lowercasing, so its predictions may differ from the original.
- Some image models were saved with an older scikit-learn version and may show a version warning.
