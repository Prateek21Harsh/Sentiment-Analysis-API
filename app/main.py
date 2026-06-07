from fastapi import FastAPI, HTTPException
from app.schemas import TextInput, SentimentResponse
from app.model import load_model, predict_sentiment

app = FastAPI(
    title="Sentiment Analysis API",
    description="Predict sentiment (positive/negative) from text using a trained ML model.",
    version="1.0.0",
)


@app.on_event("startup")
def startup_event():
    try:
        load_model()
    except FileNotFoundError as e:
        print(f"WARNING: {e}")


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict", response_model=SentimentResponse)
def predict(input_data: TextInput):
    if not input_data.text.strip():
        raise HTTPException(status_code=400, detail="Text input cannot be empty.")
    try:
        result = predict_sentiment(input_data.text)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
