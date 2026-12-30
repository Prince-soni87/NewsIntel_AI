
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = (
    "/content/gdrive/MyDrive/NewsIntel_AI/"
    "models/classifier/bert_news_classifier"
)

# Select CPU or GPU automatically
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load trained tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Load fine-tuned BERT model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(DEVICE)
model.eval()


def classify_news_bert(text):

    if not isinstance(text, str):
        raise TypeError("News text must be a string.")

    if not text.strip():
        raise ValueError("News text cannot be empty.")

    # Convert article into tokens
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    # Move inputs to selected device
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Prediction without gradient calculation
    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        predicted_id = probabilities.argmax(
            dim=1
        ).item()

        confidence = probabilities[0, predicted_id].item()

    category = model.config.id2label[predicted_id]

    return {
        "category": str(category),
        "confidence": round(float(confidence), 4)
    }
