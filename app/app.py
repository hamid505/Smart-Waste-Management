import streamlit as st
import cv2
import numpy as np
import joblib
import pandas as pd

from pathlib import Path
from skimage.feature import hog, local_binary_pattern
from datetime import datetime


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Waste Management",
    page_icon="♻️",
    layout="wide"
)


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Stage 1: Waste Detector
DETECTOR_PATH = PROJECT_ROOT / "models" / "svm_waste_detector.joblib"
DETECTOR_SCALER_PATH = PROJECT_ROOT / "models" / "waste_detector_scaler.joblib"

# Stage 2: Six-category classifier
MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model_v2.joblib"
SCALER_PATH = PROJECT_ROOT / "data" / "processed" / "scaler_v2.joblib"


# ==========================================
# LOAD ALL MODELS
# ==========================================

@st.cache_resource
def load_resources():

    detector = joblib.load(DETECTOR_PATH)
    detector_scaler = joblib.load(DETECTOR_SCALER_PATH)

    classifier = joblib.load(MODEL_PATH)
    classifier_scaler = joblib.load(SCALER_PATH)

    return (
        detector,
        detector_scaler,
        classifier,
        classifier_scaler
    )


try:
    (
        detector,
        detector_scaler,
        model,
        scaler
    ) = load_resources()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ==========================================
# CHECK FEATURE COMPATIBILITY
# ==========================================

if detector.n_features_in_ != 4414:
    st.error("Waste detector must expect 4414 features.")
    st.stop()

if detector_scaler.n_features_in_ != 4414:
    st.error("Waste detector scaler must expect 4414 features.")
    st.stop()

if model.n_features_in_ != 4415:
    st.error("Six-category model must expect 4415 features.")
    st.stop()

if scaler.n_features_in_ != 4415:
    st.error("Six-category scaler must expect 4415 features.")
    st.stop()


# ==========================================
# WASTE CATEGORIES
# ==========================================

categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

recommendations = {
    "cardboard": "Keep cardboard clean and dry. Flatten before recycling.",
    "glass": "Separate glass items and follow local recycling guidelines.",
    "metal": "Clean metal containers before recycling.",
    "paper": "Keep paper dry and free from food contamination.",
    "plastic": "Check the plastic type and local recycling rules.",
    "trash": "Place non-recyclable waste in the appropriate bin."
}


# ==========================================
# STAGE 1 FEATURE EXTRACTION
# HOG + HSV + LBP
# 4414 FEATURES
# MATCHING WASTE DETECTOR TRAINING
# ==========================================

def extract_detector_features(image):

    image = cv2.resize(image, (96, 96))

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        transform_sqrt=True,
        block_norm="L2-Hys"
    )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    hist_features = []

    for channel in range(3):

        hist = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [16],
            [0, 256]
        )

        cv2.normalize(hist, hist)

        hist_features.extend(hist.flatten())

    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform"
    )

    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(11),
        range=(0, 10),
        density=True
    )

    combined = np.concatenate([
        hog_features,
        np.array(hist_features),
        lbp_hist
    ])

    return combined.reshape(1, -1)


# ==========================================
# STAGE 2 FEATURE EXTRACTION
# HOG + LBP + HSV
# 4415 FEATURES
# MATCHING EXISTING V2 PIPELINE
# ==========================================

def extract_classifier_features(image):

    image = cv2.resize(image, (96, 96))

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        transform_sqrt=True,
        block_norm="L2-Hys"
    )

    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform"
    )

    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, 12),
        range=(0, 11),
        density=True
    )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    color_features = []

    for channel in range(3):

        histogram = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [16],
            [0, 256]
        )

        histogram = cv2.normalize(
            histogram,
            histogram
        )

        color_features.extend(
            histogram.flatten()
        )

    combined_features = np.concatenate([
        hog_features,
        lbp_hist,
        np.array(color_features)
    ])

    return combined_features.reshape(1, -1)


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("♻️ Smart Waste Management")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Prediction History",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("SVM Waste Detector")
st.sidebar.write("Test Accuracy: 97.82%")

st.sidebar.success("Random Forest V2")
st.sidebar.write("Test Accuracy: 70.75%")


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.title("♻️ Smart Waste Management System")

    st.write(
        "Upload an image. The system first detects whether "
        "it contains waste, then classifies detected waste "
        "into six categories."
    )

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload an Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.frombuffer(
            uploaded_file.getvalue(),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Invalid image. Please upload another image.")

        else:

            image_rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image_rgb,
                    caption="Uploaded Image",
                    use_container_width=True
                )

            with col2:

                st.subheader("Image Information")

                st.write("File:", uploaded_file.name)
                st.write("Width:", image.shape[1])
                st.write("Height:", image.shape[0])

            if st.button(
                "Analyze Image",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Detecting waste..."):

                    # STAGE 1: WASTE DETECTION

                    detector_features = extract_detector_features(image)

                    if detector_features.shape[1] != 4414:
                        st.error("Waste detector feature mismatch.")
                        st.stop()

                    detector_scaled = detector_scaler.transform(
                        detector_features
                    )

                    detector_prediction = int(
                        detector.predict(detector_scaled)[0]
                    )

                st.markdown("---")
                st.subheader("Analysis Result")

                # 0 = NOT WASTE
                if detector_prediction == 0:

                    st.warning("Result: NOT WASTE")

                    st.info(
                        "The waste detector classified this image "
                        "as a non-waste image. Six-category "
                        "classification was not performed."
                    )

                    st.session_state.history.append({
                        "Image": uploaded_file.name,
                        "Detection": "Not Waste",
                        "Prediction": "Not Waste",
                        "Confidence": "N/A",
                        "Date": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    })

                # 1 = GARBAGE
                elif detector_prediction == 1:

                    st.success("Result: WASTE DETECTED")

                    with st.spinner("Classifying waste category..."):

                        # STAGE 2: SIX-CATEGORY CLASSIFICATION

                        classifier_features = extract_classifier_features(
                            image
                        )

                        if classifier_features.shape[1] != 4415:
                            st.error(
                                "Six-category classifier feature mismatch."
                            )
                            st.stop()

                        classifier_scaled = scaler.transform(
                            classifier_features
                        )

                        prediction = model.predict(
                            classifier_scaled
                        )[0]

                        probabilities = model.predict_proba(
                            classifier_scaled
                        )[0]

                        score_df = pd.DataFrame({
                            "Category": model.classes_,
                            "Score (%)": probabilities * 100
                        })

                        confidence = float(
                            np.max(probabilities) * 100
                        )

                    st.subheader("Waste Classification")

                    st.success(
                        f"Predicted Category: {str(prediction).upper()}"
                    )

                    st.metric(
                        "Classifier Confidence Score",
                        f"{confidence:.2f}%"
                    )

                    st.info(
                        recommendations.get(
                            prediction,
                            "Follow local waste disposal guidelines."
                        )
                    )

                    st.caption(
                        "The classifier score is an estimate, "
                        "not a guarantee of correct classification."
                    )

                    st.subheader("Category-wise Scores")

                    st.bar_chart(
                        score_df.set_index("Category")
                    )

                    st.session_state.history.append({
                        "Image": uploaded_file.name,
                        "Detection": "Garbage",
                        "Prediction": str(prediction),
                        "Confidence": round(confidence, 2),
                        "Date": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    })


# ==========================================
# PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.title("📊 Prediction History")

    if len(st.session_state.history) == 0:

        st.info("No predictions available yet.")

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.rerun()


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About Smart Waste Management System")

    st.write("""
    This project uses traditional Machine Learning
    for waste detection and classification.

    **Stage 1 - Waste Detection**
    - Support Vector Machine (SVM)
    - HOG, HSV and LBP features
    - Garbage / Not Waste

    **Stage 2 - Waste Classification**
    - Random Forest V2
    - HOG, HSV and LBP features
    - Six waste categories

    **Waste Categories**
    - Cardboard
    - Glass
    - Metal
    - Paper
    - Plastic
    - Trash

    **Project Purpose**

    The system analyzes an uploaded image, checks whether
    it contains waste, and then predicts its waste category.

    The application does not physically sort waste.
    """)

    st.caption(
        "Model results are based on their respective test datasets. "
        "Real-world performance may vary."
    )
