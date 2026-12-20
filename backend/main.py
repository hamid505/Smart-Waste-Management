import os
import cv2
import joblib
import numpy as np

# ==========================================
# PROJECT BASE DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

from PIL import Image
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from skimage.feature import hog, local_binary_pattern

from backend.database import (
    create_history_table,
    save_prediction,
    get_prediction_history,
    get_waste_categories
)


# ==========================================
# FASTAPI APP
# ==========================================

app = FastAPI(
    title="Smart Waste Management API",
    description="ML-based Waste Detection and Classification System",
    version="1.0.0"
)


# ==========================================
# CORS CONFIGURATION
# ==========================================




# ==========================================
# CORS CONFIGURATION
# ==========================================

frontend_url = os.getenv("FRONTEND_URL", "")

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173"
]

if frontend_url:
    allowed_origins.append(frontend_url.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

DETECTOR_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "svm_waste_detector.joblib"
)

DETECTOR_SCALER_PATH = os.path.join(
    BASE_DIR, "models", "waste_detector_scaler.joblib"
)

CLASSIFIER_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest_model_v2.joblib"
)

CLASSIFIER_SCALER_PATH = os.path.join(
    BASE_DIR, "data", "processed", "scaler_v2.joblib"
)


# ==========================================
# LOAD MODELS
# ==========================================

try:
    detector_model = joblib.load(DETECTOR_MODEL_PATH)
    detector_scaler = joblib.load(DETECTOR_SCALER_PATH)

    classifier_model = joblib.load(CLASSIFIER_MODEL_PATH)
    classifier_scaler = joblib.load(CLASSIFIER_SCALER_PATH)

    print("All ML models loaded successfully!")

except Exception as error:
    raise RuntimeError(
        f"Error loading ML models: {error}"
    )


# ==========================================
# DATABASE STARTUP
# ==========================================

@app.on_event("startup")
def startup_event():

    try:
        create_history_table()

        print("Database connected successfully!")
        print("Prediction history table ready!")

    except Exception as error:
        print(f"Database startup error: {error}")


# ==========================================
# FEATURE EXTRACTION - SVM DETECTOR
# Expected: 4414 features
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

    combined_features = np.concatenate([
        hog_features,
        np.array(color_features),
        lbp_hist
    ])

    return combined_features.reshape(1, -1)


# ==========================================
# FEATURE EXTRACTION - RF CLASSIFIER
# Expected: 4415 features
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
        range=(0, 11)
    )

    lbp_hist = lbp_hist.astype("float")
    lbp_hist /= (lbp_hist.sum() + 1e-7)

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
# IMAGE PROCESSING
# ==========================================

def process_image(image_bytes):

    try:

        pil_image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image = np.array(pil_image)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

        return image

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )


# ==========================================
# HOME ROUTE
# ==========================================

@app.get("/")
def home():

    return {
        "success": True,
        "message": "Smart Waste Management API is running!"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/api/health")
def health_check():

    try:

        from backend.database import test_connection

        database_status = test_connection()

        return {
            "success": True,
            "api": "connected",
            "database": "connected",
            "database_name": database_status["db_name"]
        }

    except Exception as error:

        return {
            "success": False,
            "api": "connected",
            "database": "disconnected",
            "error": str(error)
        }


# ==========================================
# WASTE PREDICTION API
# ==========================================

@app.post("/api/predict")
async def predict_waste(file: UploadFile = File(...)):

    allowed_extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    ]

    filename = file.filename or "uploaded_image"

    extension = os.path.splitext(filename)[1].lower()

    if extension not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG, PNG and WEBP images are allowed."
        )

    try:

        image_bytes = await file.read()

        if not image_bytes:

            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        image = process_image(image_bytes)

        # ------------------------------
        # STAGE 1: WASTE DETECTION
        # ------------------------------

        detector_features = extract_detector_features(
            image
        )

        if detector_features.shape[1] != detector_scaler.n_features_in_:
            raise ValueError(
                f"SVM feature mismatch: got {detector_features.shape[1]}, "
                f"expected {detector_scaler.n_features_in_}"
            )

        detector_features = detector_scaler.transform(
            detector_features
        )

        detection_result = detector_model.predict(
            detector_features
        )[0]

        # ------------------------------
        # NOT WASTE
        # ------------------------------

        if str(detection_result).lower() in [
            "0",
            "non-waste",
            "not waste",
            "non_waste"
        ]:

            detection = "Not Waste"
            prediction = "Not Waste"
            confidence = None

            message = "No waste detected in this image."

        else:

            # ------------------------------
            # STAGE 2: WASTE CLASSIFICATION
            # ------------------------------

            classifier_features = extract_classifier_features(
                image
            )

            if classifier_features.shape[1] != classifier_scaler.n_features_in_:
                raise ValueError(
                    f"Random Forest feature mismatch: "
                    f"got {classifier_features.shape[1]}, "
                    f"expected {classifier_scaler.n_features_in_}"
                )

            classifier_features = classifier_scaler.transform(
                classifier_features
            )

            prediction = classifier_model.predict(
                classifier_features
            )[0]

            detection = "Waste Detected"

            confidence = None

            if hasattr(classifier_model, "predict_proba"):

                probabilities = classifier_model.predict_proba(
                    classifier_features
                )[0]

                confidence = round(
                    float(np.max(probabilities)) * 100,
                    2
                )

            message = "Waste successfully detected and classified."

        # ------------------------------
        # SAVE RESULT IN DATABASE
        # ------------------------------

        history_id = save_prediction(
            detection=detection,
            prediction=str(prediction),
            confidence=confidence,
            image_name=os.path.basename(filename)
        )

        return {
            "success": True,
            "history_id": history_id,
            "detection": detection,
            "prediction": str(prediction),
            "confidence": confidence,
            "message": message
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(error)}"
        )


# ==========================================
# PREDICTION HISTORY API
# ==========================================

@app.get("/api/history")
def prediction_history():

    try:

        records = get_prediction_history()

        return {
            "success": True,
            "total": len(records),
            "history": records
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"History error: {str(error)}"
        )


# ==========================================
# STATISTICS API
# ==========================================

@app.get("/api/statistics")
def statistics():

    try:

        records = get_prediction_history()

        total_predictions = len(records)

        waste_detected = sum(
            1 for record in records
            if record["detection"] == "Waste Detected"
        )

        not_waste = sum(
            1 for record in records
            if record["detection"] == "Not Waste"
        )

        category_counts = {}

        for record in records:

            if record["detection"] == "Waste Detected":

                category = str(
                    record["prediction"]
                ).lower()

                category_counts[category] = (
                    category_counts.get(category, 0) + 1
                )

        return {
            "success": True,
            "total_predictions": total_predictions,
            "waste_detected": waste_detected,
            "not_waste": not_waste,
            "category_counts": category_counts
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Statistics error: {str(error)}"
        )


# ==========================================
# WASTE CATEGORIES API
# ==========================================

@app.get("/api/categories")
def get_categories():

    try:

        categories = get_waste_categories()

        return {
            "success": True,
            "total": len(categories),
            "categories": categories
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Categories error: {str(error)}"
        )
