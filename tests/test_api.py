
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health_api():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_home_api():
    response = client.get("/")
    assert response.status_code == 200


def test_frequency_summary():
    payload = {
        "text": "AI is growing rapidly. AI is transforming healthcare. Companies invest in AI.",
        "num_sentences": 2,
        "method": "frequency"
    }
    response = client.post("/summarize/", json=payload)
    assert response.status_code == 200
    assert response.json()["method"] == "frequency"


def test_textrank_summary():
    payload = {
        "text": "AI is growing rapidly. AI is transforming healthcare. Companies invest in AI.",
        "num_sentences": 2,
        "method": "textrank"
    }
    response = client.post("/summarize/", json=payload)
    assert response.status_code == 200
    assert response.json()["method"] == "textrank"


def test_tfidf_classification():
    payload = {
        "text": "The football team won the sports championship.",
        "model": "tfidf"
    }
    response = client.post("/classify/", json=payload)
    assert response.status_code == 200
    assert response.json()["model"] == "tfidf"


def test_bert_classification():
    payload = {
        "text": "Artificial intelligence is transforming technology.",
        "model": "bert"
    }
    response = client.post("/classify/", json=payload)
    assert response.status_code == 200
    assert response.json()["model"] == "bert"


def test_invalid_classification_model():
    payload = {
        "text": "AI is growing.",
        "model": "random"
    }
    response = client.post("/classify/", json=payload)
    assert response.status_code == 422


def test_invalid_summarization_method():
    payload = {
        "text": "AI is growing.",
        "num_sentences": 2,
        "method": "random"
    }
    response = client.post("/summarize/", json=payload)
    assert response.status_code == 422
