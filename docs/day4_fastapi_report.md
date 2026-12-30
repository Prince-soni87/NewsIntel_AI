
# Day 4: FastAPI Backend Development

## 1. Objective
Develop a REST API backend for NewsIntel AI to connect the frontend
with machine learning and NLP services.

## 2. Technologies Used

- FastAPI: Python framework for building REST APIs.
- Uvicorn: ASGI server used to run the FastAPI application.
- Pydantic: Request validation and data handling.
- Joblib: Loading the saved TF-IDF vectorizer and classifier.
- PyTorch: Running the fine-tuned BERT classification model.
- Transformers: Loading the BERT tokenizer and model.
- Pytest: Automated testing.

## 3. Backend Architecture

User / Frontend
       |
       v
    FastAPI
       |
       |---- Classification API
       |        |---- TF-IDF Classifier
       |        |---- BERT Classifier
       |
       |---- Summarization API
                |---- Frequency Summarizer
                |---- TextRank Summarizer
       |
       v
    JSON Response

## 4. API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | / | Welcome message |
| GET | /health | Health check |
| POST | /classify/ | News classification |
| POST | /summarize/ | News summarization |

## 5. Classification API

Supports two models:

- TF-IDF with Logistic Regression.
- Fine-tuned BERT.

The user can select the model through the request field.

Response includes:
- Model name
- Predicted category
- Model confidence

## 6. Summarization API

Supports two extractive summarization methods:

- Frequency-based summarization.
- TextRank summarization.

The request accepts article text, number of sentences,
and summarization method.

## 7. Input Validation

Pydantic validates request fields.

Examples of invalid requests:
- Empty text.
- Invalid classification model.
- Invalid summarization method.
- Zero or negative sentence count.

Invalid request fields return HTTP 422.

## 8. Testing

Automated API tests using FastAPI TestClient and Pytest:

- Health API
- Home API
- Frequency summarization
- TextRank summarization
- TF-IDF classification
- BERT classification
- Invalid classification model
- Invalid summarization method

Result: 8 API tests passed.

Existing summarization service tests: 24 passed.

## 9. API Documentation

FastAPI automatically provides interactive Swagger documentation
at the /docs endpoint.

## 10. Current Limitations

- Model paths currently use the Google Drive project location.
- BERT inference requires more memory and processing than TF-IDF.
- Confidence scores represent model estimates, not guaranteed correctness.
- Frontend integration is not completed yet.

## 11. Next Step

Develop the Streamlit frontend and connect it to the FastAPI backend.
