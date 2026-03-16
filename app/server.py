import os
import time
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Create FastAPI app
app = FastAPI(
    title="AI Text Insight Service",
    description="Sentiment analysis API",
    version="1.0.0"
)

APP_START_TIME = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")


# Request schema
class TextInput(BaseModel):
    text: str


def read_version():
    try:
        with open(os.path.join(BASE_DIR, "version.txt"), "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return "unknown"


def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        raise RuntimeError(f"Could not load model.pkl: {e}")


MODEL = load_model()


@app.get("/")
def home():
    return {
        "service": "ai-text-insight-service",
        "message": "POST /analyze with JSON {'text': '...'}",
        "version": read_version()
    }


@app.get("/health")
def health():
    return {
        "status": "UP",
        "uptime_since": APP_START_TIME,
        "version": read_version()
    }


@app.post("/analyze")
def analyze(data: TextInput):

    text = data.text

    if not text.strip():
        raise HTTPException(status_code=400, detail="Text must not be empty")

    prediction = MODEL.predict([text])[0]

    confidence = None
    if hasattr(MODEL, "predict_proba"):
        confidence = float(max(MODEL.predict_proba([text])[0]))

    return {
        "text": text,
        "sentiment": prediction,
        "confidence": confidence
    }
