
import os
import joblib

PROJECT_DIR = "/content/gdrive/MyDrive/NewsIntel_AI"

MODEL_DIR = os.path.join(
    PROJECT_DIR, "models", "classifier"
)

VECTORIZER_PATH = os.path.join(
    MODEL_DIR, "tfidf_vectorizer.pkl"
)

CLASSIFIER_PATH = os.path.join(
    MODEL_DIR, "news_classifier.pkl"
)

# Load trained models
vectorizer = joblib.load(VECTORIZER_PATH)
classifier = joblib.load(CLASSIFIER_PATH)


def classify_news(text):

    if not isinstance(text, str):
        raise TypeError("News text must be a string.")

    if not text.strip():
        raise ValueError("News text cannot be empty.")

    text_vector = vectorizer.transform([text])

    prediction = classifier.predict(text_vector)[0]

    probabilities = classifier.predict_proba(text_vector)[0]

    confidence = float(max(probabilities))

    return {
        "category": str(prediction),
        "confidence": round(confidence, 4)
    }
