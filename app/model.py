import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / "model" / "sentiment_model.joblib"
VECTORIZER_PATH = Path(__file__).parent.parent / "model" / "tfidf_vectorizer.joblib"

_model = None
_vectorizer = None


def load_model():
    global _model, _vectorizer
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Train the model using the notebook and place the .joblib files in the model/ directory."
        )
    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"Vectorizer file not found at {VECTORIZER_PATH}. "
            "Train the model using the notebook and place the .joblib files in the model/ directory."
        )
    _model = joblib.load(MODEL_PATH)
    _vectorizer = joblib.load(VECTORIZER_PATH)


def predict_sentiment(text: str) -> dict:
    if _model is None or _vectorizer is None:
        load_model()

    text_vectorized = _vectorizer.transform([text])
    prediction = _model.predict(text_vectorized)[0]
    probabilities = _model.predict_proba(text_vectorized)[0]
    confidence = float(max(probabilities))

    sentiment = "positive" if prediction == 1 else "negative"

    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
    }
