import csv
import html
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "SMSSpamCollection"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.20
LABELS = ["ham", "spam"]

NEGATION_WORDS = {
    "no", "not", "nor", "never", "none", "nobody", "nothing",
    "neither", "nowhere", "cannot", "cant", "couldnt", "didnt",
    "doesnt", "dont", "hadnt", "hasnt", "havent", "isnt", "mustnt",
    "shouldnt", "wasnt", "werent", "wont", "wouldnt"
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS

CONTRACTIONS = {
    "won't": "will not",
    "can't": "cannot",
    "cannot": "cannot",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "hasn't": "has not",
    "haven't": "have not",
    "hadn't": "had not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "i've": "i have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "you'll": "you will",
    "we'll": "we will",
    "they'll": "they will",
    "i'd": "i would",
    "you'd": "you would",
    "we'd": "we would",
    "they'd": "they would"
}


def clean_text(message):
    if pd.isna(message):
        return ""

    message = html.unescape(str(message))
    message = BeautifulSoup(message, "html.parser").get_text(" ")
    message = message.lower()

    for contraction, expanded in CONTRACTIONS.items():
        message = re.sub(
            r"(?<!\w)" + re.escape(contraction) + r"(?!\w)",
            expanded,
            message
        )

    # Remove numeric sequences before punctuation and whitespace normalization.
    message = re.sub(r"\d+", " ", message)

    message = re.sub(r"(?<=\w)['’](?=\w)", "", message)
    message = re.sub(r"[^\w\s]", " ", message, flags=re.UNICODE)
    message = re.sub(r"_+", " ", message)
    message = re.sub(r"\s+", " ", message).strip()

    words = [word for word in message.split() if word not in STOP_WORDS]
    return " ".join(words)


sys.modules.setdefault("text_classification", sys.modules[__name__])
clean_text.__module__ = "text_classification"


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    data = pd.read_csv(
        DATA_FILE,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
        quoting=csv.QUOTE_NONE
    )

    data = data.dropna(subset=["label", "message"]).copy()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str).str.strip()
    data = data[data["label"].isin(LABELS)]
    data = data[data["message"] != ""]

    original_rows = len(data)
    label_counts = data.groupby("message")["label"].nunique()

    if (label_counts > 1).any():
        raise ValueError("Some identical messages have different labels. Check the dataset.")

    data = data.drop_duplicates(subset=["message", "label"]).reset_index(drop=True)
    duplicates_removed = original_rows - len(data)

    if data.empty or data["label"].nunique() != 2:
        raise ValueError("The dataset must contain both ham and spam messages.")

    return data, original_rows, duplicates_removed


def make_model(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, lowercase=False)),
        ("classifier", classifier)
    ])


def save_evaluation(name, model, x_test, y_test):
    predictions = model.predict(x_test)
    report = classification_report(
        y_test, predictions, labels=LABELS, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=LABELS)
    details = classification_report(
        y_test, predictions, labels=LABELS, output_dict=True, zero_division=0
    )

    file_name = name.lower().replace(" ", "_")
    (OUTPUT_DIR / f"{file_name}_report.txt").write_text(report, encoding="utf-8")

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual ham", "Actual spam"],
        columns=["Predicted ham", "Predicted spam"]
    )
    matrix_df.to_csv(OUTPUT_DIR / f"{file_name}_confusion_matrix.csv")

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Ham precision": details["ham"]["precision"],
        "Ham recall": details["ham"]["recall"],
        "Ham F1": details["ham"]["f1-score"],
        "Spam precision": details["spam"]["precision"],
        "Spam recall": details["spam"]["recall"],
        "Spam F1": details["spam"]["f1-score"]
    }


def train_models():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    data, original_rows, duplicates_removed = load_data()
    x = data["message"]
    y = data["label"]

    print("Dataset rows:", original_rows)
    print("Repeated rows removed:", duplicates_removed)
    print("Messages used:", len(data))
    print("Class counts:")
    print(y.value_counts())

    examples = pd.DataFrame({"Original message": x.head(15)})
    examples["Cleaned message"] = examples["Original message"].apply(clean_text)
    examples.to_csv(OUTPUT_DIR / "text_cleaning_examples.csv", index=False)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    spam_scorer = make_scorer(f1_score, pos_label="spam", zero_division=0)

    lr_grid = {
        "classifier__C": [0.5, 1, 2]
    }
    lr_search = GridSearchCV(
        make_model(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        lr_grid,
        scoring=spam_scorer,
        cv=3,
        n_jobs=1
    )
    print("\nTraining Logistic Regression...")
    lr_search.fit(x_train, y_train)
    logistic_model = lr_search.best_estimator_
    joblib.dump(logistic_model, MODEL_DIR / "logistic_regression.joblib")
    print("Best Logistic Regression settings:", lr_search.best_params_)

    svm_grid = {
        "classifier__C": [0.5, 1, 2]
    }
    svm_search = GridSearchCV(
        make_model(LinearSVC(random_state=RANDOM_STATE)),
        svm_grid,
        scoring=spam_scorer,
        cv=3,
        n_jobs=1
    )
    print("\nTraining Linear SVM...")
    svm_search.fit(x_train, y_train)
    svm_model = svm_search.best_estimator_
    joblib.dump(svm_model, MODEL_DIR / "linear_svm.joblib")
    print("Best Linear SVM settings:", svm_search.best_params_)

    ensemble = VotingClassifier(
        estimators=[
            ("logistic_regression", logistic_model),
            ("linear_svm", svm_model)
        ],
        voting="hard"
    )
    ensemble.fit(x_train, y_train)
    joblib.dump(ensemble, MODEL_DIR / "ensemble_voting.joblib")

    models = [
        ("Logistic Regression", logistic_model),
        ("Linear SVM", svm_model),
        ("Voting Ensemble", ensemble)
    ]

    results = []
    for name, model in models:
        results.append(save_evaluation(name, model, x_test, y_test))

    results_df = pd.DataFrame(results).sort_values("Spam F1", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    best_model = dict(models)[best_name]
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")

    print("\nResults on the test set:")
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nBest model by Spam F1:", best_name)
    print("Models saved in:", MODEL_DIR)
    print("Reports saved in:", OUTPUT_DIR)


def predict_message(message):
    if not message.strip():
        raise ValueError("Please enter a message first.")

    model_file = MODEL_DIR / "best_model.joblib"
    if not model_file.exists():
        raise FileNotFoundError("Model not found. Run the training first.")

    model = joblib.load(model_file)
    return model.predict([message])[0]


def main():
    if len(sys.argv) > 1 and sys.argv[1].lower() == "predict":
        message = " ".join(sys.argv[2:]).strip()
        if not message:
            print('Usage: python text_classification.py predict "Your message"')
            raise SystemExit(2)

        print("Prediction:", predict_message(message))
    else:
        train_models()


if __name__ == "__main__":
    main()
