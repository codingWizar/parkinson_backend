"""
To run this backend:

1️⃣ Install dependencies:
   pip install fastapi uvicorn librosa pandas numpy joblib scikit-learn psycopg2-binary

2️⃣ Start the API server:
   uvicorn app:app --reload
"""

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import joblib
import os
import psycopg2
from psycopg2.extras import RealDictCursor
from parkinson import classical_feats, load_trim  # 👈 your feature extraction functions

# ======================================
# Database Connection
# ======================================
def get_db_connection():
    try:
        conn = psycopg2.connect(
            host="localhost",
            database="speech_app",
            user="postgres",
            password="your_password",  # 👈 same as in db.js
            cursor_factory=RealDictCursor
        )
        print("✅ Database connected successfully.")
        return conn
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        return None


# ======================================
# Load Model + Preprocessing Pipeline
# ======================================
PIPELINE_PATH = "preprocessing_pipeline.joblib"
MODEL_PATH = "best_ML_model_RandomForest.joblib"

if os.path.exists(PIPELINE_PATH) and os.path.exists(MODEL_PATH):
    pipeline = joblib.load(PIPELINE_PATH)
    model = joblib.load(MODEL_PATH)
    print("✅ Model & preprocessing pipeline loaded successfully.")
else:
    pipeline = None
    model = None
    print("⚠️ Warning: Model or pipeline not found. Place the .joblib files in the same directory.")


# ======================================
# Initialize FastAPI
# ======================================
app = FastAPI(title="🧠 Parkinson’s Detection API")

# Allow frontend (React / HTML / any origin)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict later e.g., ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================
# Routes
# ======================================

@app.get("/")
def home():
    return {"message": "✅ Parkinson’s Detection API is running!"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accepts a .wav file, extracts features, predicts Parkinson’s,
    and logs the result in the PostgreSQL database.
    """
    try:
        # Ensure model & pipeline are loaded
        if model is None or pipeline is None:
            return {
                "status": "error",
                "error": "Model or preprocessing pipeline not loaded. Please ensure .joblib files are present."
            }

        # --- Save uploaded file ---
        os.makedirs("uploads", exist_ok=True)
        file_path = os.path.join("uploads", file.filename)
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # --- Extract classical features ---
        feats = classical_feats(file_path)
        if not feats or len(feats) == 0:
            return {"status": "error", "error": "Feature extraction failed. Check the input audio file."}

        # --- Prepare DataFrame for model ---
        X = pd.DataFrame([feats]).fillna(0)
        X_trans = pipeline.transform(X)

        # --- Make Prediction ---
        pred = model.predict(X_trans)[0]
        proba = None
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(X_trans)[0][1])

        result = "🧠 Parkinson Detected" if pred == 1 else "🗣️ Healthy Voice"

        # --- Log Result to Database ---
        conn = get_db_connection()
        waveform_id = None
        if conn:
            cur = conn.cursor()

            # Insert waveform record
            cur.execute(
                """
                INSERT INTO patient_waveforms (patient_id, waveform_file)
                VALUES (%s, %s)
                RETURNING id;
                """,
                (1, file_path)  # TODO: replace 1 with dynamic patient_id from frontend
            )
            waveform_id = cur.fetchone()["id"]

            # Update patient's last problem description
            cur.execute(
                """
                UPDATE patients
                SET problem_description = %s, updated_at = CURRENT_TIMESTAMP
                WHERE id = %s;
                """,
                (f"Last prediction: {result}", 1)
            )

            conn.commit()
            cur.close()
            conn.close()
            print("✅ Prediction and file info saved to database.")

        # --- Return Response ---
        return {
            "status": "success",
            "filename": file.filename,
            "prediction": result,
            "probability": round(proba, 3) if proba else None,
            "waveform_id": waveform_id
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}
