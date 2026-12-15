from pathlib import Path
import sys
import types
import cv2
import joblib
import numpy as np
import streamlit as st
from skimage.feature import hog, local_binary_pattern

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
NUMERICAL_DIR = ROOT_DIR / "part_a_numerical" / "models"
FLOWERS_DIR = ROOT_DIR / "part_b_flowers" / "models"
TEXT_DIR = ROOT_DIR / "part_c_text" / "models"
sys.path.insert(0, str(ROOT_DIR / "part_c_text" / "notebooks"))

import text_preprocessing

IMAGE_SIZE = (128, 128)
CROP_RATIO = 0.8

st.set_page_config(
    page_title="ML Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.stApp {
    background: #f5f7fb;
}
[data-testid="stHeader"] {
    background: rgba(245, 247, 251, 0.9);
}
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}
.hero {
    padding: 1.7rem 2rem;
    border-radius: 18px;
    color: white;
    background: linear-gradient(115deg, #172554, #1d4ed8);
    margin-bottom: 1.5rem;
}
.hero h1 {
    color: white;
    margin-bottom: .3rem;
    font-size: 2.1rem;
}
.hero p {
    color: #dbeafe;
    margin: 0;
    font-size: 1rem;
}
.section-note {
    color: #64748b;
    margin-top: -0.4rem;
}
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5eaf2;
    padding: 1rem;
    border-radius: 14px;
}
div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 2.7rem;
}
</style>
""",
    unsafe_allow_html=True,
)


def show_page_header():
    st.markdown(
        """
<div class="hero">
<h1>Machine Learning Studio</h1>
<p>One place to try numerical prediction, flower recognition,
and SMS spam detection.</p>
</div>
""",
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_bundle(file_path):
    return joblib.load(file_path)


def show_missing_model(path, section_name):
    st.warning(
        f"The {section_name} model file was not found:\n\n"
        f"{path}"
    )
    st.info(
        "Put the saved model in the project folder shown in the setup guide. "
        "The app is ready to use it once the file is available."
    )


def base_features(bgr, image_size):
    bgr = cv2.resize(bgr, image_size, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_float = gray.astype(np.float32) / 255.0

    features = [
        hog(
            gray_float,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
        ),
        hog(
            gray_float,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
        ),
    ]

    height, width = hsv.shape[:2]
    y_edges = np.linspace(0, height, 5, dtype=int)
    x_edges = np.linspace(0, width, 5, dtype=int)

    for row in range(4):
        for col in range(4):
            histogram = cv2.calcHist(
                [hsv[y_edges[row]:y_edges[row + 1], x_edges[col]:x_edges[col + 1]]],
                [0, 1, 2],
                None,
                [8, 4, 4],
                [0, 180, 0, 256, 0, 256],
            ).flatten()
            features.append(histogram / (histogram.sum() + 1e-8))

    for channel, bins, value_range in [
        (0, 36, 180),
        (1, 16, 256),
        (2, 16, 256),
    ]:
        histogram = cv2.calcHist(
            [hsv], [channel], None, [bins], [0, value_range]
        ).flatten()
        features.append(histogram / (histogram.sum() + 1e-8))

    features.append(hsv.reshape(-1, 3).mean(axis=0) / 255.0)
    features.append(hsv.reshape(-1, 3).std(axis=0) / 255.0)

    lbp = local_binary_pattern(gray, 8, 1, "uniform")
    histogram, _ = np.histogram(lbp, bins=10, range=(0, 10))
    features.append(histogram / (histogram.sum() + 1e-8))

    return np.concatenate(features)


def extract_flower_features(bgr, image_size=IMAGE_SIZE, crop_ratio=CROP_RATIO):
    if bgr is None:
        raise ValueError("The uploaded image could not be read.")

    height, width = bgr.shape[:2]
    crop_y = int(height * (1 - crop_ratio) / 2)
    crop_x = int(width * (1 - crop_ratio) / 2)
    cropped = bgr[crop_y:height - crop_y, crop_x:width - crop_x]

    base = base_features(cropped, image_size)

    resized = cv2.resize(cropped, image_size, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    _, mask = cv2.threshold(
        hsv[..., 1],
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )

    extra_features = [np.array([mask.mean() / 255.0])]

    for channel, bins, value_range in [
        (0, 36, 180),
        (1, 16, 256),
        (2, 16, 256),
    ]:
        histogram = cv2.calcHist(
            [hsv], [channel], mask, [bins], [0, value_range]
        ).flatten()
        extra_features.append(histogram / (histogram.sum() + 1e-8))

    foreground = mask > 0
    if foreground.any():
        extra_features.append(hsv[foreground].mean(axis=0) / 255.0)
    else:
        extra_features.append(np.zeros(3))

    return np.concatenate([base] + extra_features).astype(np.float32)


def get_image_settings(bundle):
    size = tuple(bundle.get("image_size", IMAGE_SIZE))
    crop = float(bundle.get("crop", CROP_RATIO))
    return size, crop


def predict_with_logistic(image_bytes, bundle):
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    image_size, crop = get_image_settings(bundle)
    features = extract_flower_features(bgr, image_size, crop).reshape(1, -1)
    scaled = bundle["scaler"].transform(features)
    prediction = bundle["model"].predict(scaled)[0]

    confidence = None
    if hasattr(bundle["model"], "predict_proba"):
        confidence = float(np.max(bundle["model"].predict_proba(scaled)[0]))

    return str(prediction), confidence


def predict_with_knn(image_bytes, bundle):
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    image_size, crop = get_image_settings(bundle)
    features = extract_flower_features(bgr, image_size, crop).reshape(1, -1)
    scaled = bundle["scaler"].transform(features)
    reduced = bundle["lda"].transform(bundle["pca"].transform(scaled))
    prediction = bundle["knn"].predict(reduced)[0]
    confidence = float(np.max(bundle["knn"].predict_proba(reduced)[0]))

    return str(prediction), confidence


def predict_with_kmeans(image_bytes, bundle):
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    image_size, crop = get_image_settings(bundle)
    features = extract_flower_features(bgr, image_size, crop).reshape(1, -1)
    scaled = bundle["scaler"].transform(features)
    reduced = bundle["pca"].transform(scaled)
    cluster = int(bundle["kmeans"].predict(reduced)[0])
    label = bundle["mapping"][cluster]

    return str(label), cluster


def numerical_tab():
    st.subheader("Numerical prediction")
    st.markdown(
        '<p class="section-note">Estimate the number of bike rentals using '
        'the Bike Sharing features.</p>',
        unsafe_allow_html=True,
    )

    preprocessor_path = NUMERICAL_DIR / "preprocessor.pkl"
    linear_path = NUMERICAL_DIR / "linear_regression.pkl"
    knn_path = NUMERICAL_DIR / "knn_regressor.pkl"

    numerical_files_ready = all(
        path.exists() for path in (preprocessor_path, linear_path, knn_path)
    )

    if not numerical_files_ready:
        st.warning("One or more numerical model files are missing.")
        st.markdown(f"Expected inside: `{NUMERICAL_DIR}`")

    with st.form("numerical_prediction_form"):
        st.markdown("#### Time and calendar information")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            season = st.selectbox(
                "Season", [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"
                }[x],
            )
            year = st.selectbox(
                "Year", [0, 1],
                format_func=lambda x: "2011" if x == 0 else "2012",
            )
        with col2:
            month = st.selectbox("Month", list(range(1, 13)), index=5)
            hour = st.slider("Hour", 0, 23, 8)
        with col3:
            holiday = st.selectbox(
                "Holiday", [0, 1], format_func=lambda x: "Yes" if x else "No"
            )
            weekday = st.selectbox("Weekday (0 = Sunday)", list(range(7)))
        with col4:
            workingday = st.selectbox(
                "Working day", [0, 1], format_func=lambda x: "Yes" if x else "No"
            )
            weather = st.selectbox("Weather situation", [1, 2, 3, 4])

        st.markdown("#### Weather conditions")
        col5, col6, col7, col8 = st.columns(4)
        with col5:
            temp = st.slider("Temperature (0-1)", 0.0, 1.0, 0.5, 0.01)
        with col6:
            atemp = st.slider("Feels-like temperature (0-1)", 0.0, 1.0, 0.5, 0.01)
        with col7:
            humidity = st.slider("Humidity (0-1)", 0.0, 1.0, 0.5, 0.01)
        with col8:
            windspeed = st.slider("Wind speed (0-1)", 0.0, 1.0, 0.2, 0.01)

        model_choice = st.selectbox(
            "Choose a model",
            ["Linear Regression", "KNN Regressor"],
        )
        submitted = st.form_submit_button("Predict bike rentals", type="primary")

    if submitted:
        if not numerical_files_ready:
            st.error(
                "The numerical model files are missing. "
                "Check the part_a_numerical/models folder."
            )
            return

        try:
            preprocessor = load_bundle(preprocessor_path)
            linear_model = load_bundle(linear_path)
            knn_model = load_bundle(knn_path)

            input_data = {
                "season": season,
                "yr": year,
                "mnth": month,
                "hr": hour,
                "holiday": holiday,
                "weekday": weekday,
                "workingday": workingday,
                "weathersit": weather,
                "temp": temp,
                "atemp": atemp,
                "hum": humidity,
                "windspeed": windspeed,
            }

            import pandas as pd

            input_frame = pd.DataFrame([input_data])
            processed = pd.DataFrame(
                preprocessor.transform(input_frame),
                columns=preprocessor.get_feature_names_out(),
            )

            if model_choice == "Linear Regression":
                model = linear_model
            else:
                model = knn_model

            prediction = float(model.predict(processed)[0])
            st.success("Prediction completed")
            st.metric("Estimated bike rentals", f"{max(0, prediction):,.0f}")
            st.caption("This is the model's estimate for the selected hour.")
        except Exception as error:
            st.error(f"Could not make the prediction: {error}")


def image_tab():
    st.subheader("Flower image classification")
    st.markdown(
        '<p class="section-note">Upload a flower image and choose one of the '
        'models trained by the image team.</p>',
        unsafe_allow_html=True,
    )

    uploaded_image = st.file_uploader(
        "Choose a flower image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="flower_upload",
    )

    model_choice = st.selectbox(
        "Choose a model",
        ["Logistic Regression", "KNN Classifier", "K-Means"],
    )

    if uploaded_image is None:
        st.info("Upload an image to get started.")
        return

    image_bytes = uploaded_image.getvalue()
    st.image(image_bytes, caption="Uploaded image", width=360)

    if not st.button("Classify flower", type="primary"):
        return

    try:
        if model_choice == "Logistic Regression":
            path = FLOWERS_DIR / "member3_logistic_regression_bundle.joblib"
            if not path.exists():
                show_missing_model(path, "Logistic Regression")
                return
            bundle = load_bundle(path)
            prediction, confidence = predict_with_logistic(image_bytes, bundle)

        elif model_choice == "KNN Classifier":
            path = FLOWERS_DIR / "member4_knn_bundle.joblib"
            if not path.exists():
                show_missing_model(path, "KNN")
                return
            bundle = load_bundle(path)
            prediction, confidence = predict_with_knn(image_bytes, bundle)

        else:
            path = next(
                FLOWERS_DIR.glob("member4_kmeans_bundle*.joblib"),
                FLOWERS_DIR / "member4_kmeans_bundle.joblib",
            )
            if not path.exists():
                show_missing_model(path, "K-Means")
                return
            bundle = load_bundle(path)
            prediction, cluster = predict_with_kmeans(image_bytes, bundle)
            confidence = None

        st.success(f"Predicted flower: **{prediction.title()}**")

        if confidence is not None:
            st.metric("Model confidence", f"{confidence * 100:.1f}%")
        else:
            st.caption(
                f"K-Means assigned this image to cluster {cluster}; "
                "the saved cluster-to-label mapping gives the displayed class."
            )

    except Exception as error:
        st.error(f"Could not classify this image: {error}")


TEXT_MODELS = {
    "Best model": "linear_svm.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Linear SVM": "linear_svm.joblib",
    "Voting Ensemble": "ensemble_voting.joblib",
}


def clean_text(text):
    return text.lower()


def load_voting_model(path):
    if "text_classification" not in sys.modules:
        module = types.ModuleType("text_classification")
        module.clean_text = clean_text
        sys.modules["text_classification"] = module
    return load_bundle(path)


@st.cache_resource
def prepare_nltk():
    text_preprocessing.download_nltk_data()


def text_tab():
    st.subheader("SMS spam detection")
    st.markdown(
        '<p class="section-note">Write or paste a message. The saved text '
        'pipeline handles its own cleaning and TF-IDF conversion.</p>',
        unsafe_allow_html=True,
    )

    message = st.text_area(
        "Message",
        height=170,
        placeholder="Enter your message here :",
    )

    model_choice = st.selectbox(
        "Choose a model",
        list(TEXT_MODELS),
    )

    if not st.button("Check message", type="primary"):
        return

    if not message.strip():
        st.warning("Please enter a message first.")
        return

    try:
        path = TEXT_DIR / TEXT_MODELS[model_choice]
        if not path.exists():
            show_missing_model(path, "text classification")
            return

        if model_choice == "Voting Ensemble":
            model = load_voting_model(path)
            prediction = str(model.predict([message])[0]).strip().lower()
        else:
            vectorizer_path = TEXT_DIR / "tfidf_vectorizer.joblib"
            if not vectorizer_path.exists():
                show_missing_model(vectorizer_path, "text classification")
                return

            prepare_nltk()
            processed = text_preprocessing.full_pipeline(message)
            vector = load_bundle(vectorizer_path).transform([processed])
            label = int(load_bundle(path).predict(vector)[0])
            prediction = "spam" if label == 1 else "ham"

        if prediction == "spam":
            st.error("This message was classified as SPAM.")
        elif prediction == "ham":
            st.success("This message was classified as HAM (normal message).")

    except Exception as error:
        st.error(f"Could not run the text model: {error}")


def main():
    show_page_header()

    with st.sidebar:
        st.title("ML Studio")
        st.divider()
        st.write("Choose a task from the tabs in the main page.")
    numerical, images, text = st.tabs(
        ["📊 Numerical prediction", "🌼 Image classification", "✉️ Text classification"]
    )

    with numerical:
        numerical_tab()

    with images:
        image_tab()

    with text:
        text_tab()

    st.divider()
    st.caption("Machine Learning Project • Streamlit interface")


if __name__ == "__main__":
    main()