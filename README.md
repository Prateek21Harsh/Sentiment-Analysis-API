# Sentiment Analysis API

A production-ready sentiment analysis REST API built with FastAPI, scikit-learn, and Docker.

## Architecture

```
User → HTTP POST /predict → Docker Container → FastAPI → Load Model → Predict → JSON Response
```

## Project Structure

```
SentimentAnalysisApi/
├── app/
│   ├── main.py           # FastAPI application & endpoints
│   ├── model.py          # Model loading & prediction logic
│   └── schemas.py        # Request/Response schemas
├── model/
│   ├── sentiment_model.joblib      # Trained model (you add this)
│   └── tfidf_vectorizer.joblib     # Fitted vectorizer (you add this)
├── notebooks/
│   └── train_model.ipynb # Model training notebook (for Colab)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Train the Model

1. Open `notebooks/train_model.ipynb` in Google Colab
2. Run all cells to train on the IMDB dataset
3. Download the generated files:
   - `sentiment_model.joblib`
   - `tfidf_vectorizer.joblib`
4. Place both files in the `model/` directory

### 2. Run from Docker Hub

```bash
docker pull harsh21sharma/sentiment-analysis-api:latest
docker run -p 8000:8000 harsh21sharma/sentiment-analysis-api:latest
```

The API will be available at `http://localhost:8000`.

### 3. Run with Docker (build locally)

```bash
docker compose up --build
```

The API will be available at `http://localhost:8000`.

### 3. Run Locally (without Docker)

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

### Predict Sentiment

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was amazing! I absolutely loved it."}'
```

**Response:**
```json
{
  "text": "This movie was amazing! I absolutely loved it.",
  "sentiment": "positive",
  "confidence": 0.9234
}
```

## Sample Inputs

```bash
# Positive sentiment
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Absolutely brilliant performance. The cast delivered every scene perfectly."}'

# Negative sentiment
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "A complete waste of two hours. The plot made no sense at all."}'

# Mixed/Neutral
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The cinematography was stunning but the story felt flat and predictable."}'

# Short input
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Loved it!"}'

# Sarcastic tone
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Oh great, another sequel nobody asked for. Truly groundbreaking cinema."}'
```

## API Docs

FastAPI auto-generates interactive docs:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
