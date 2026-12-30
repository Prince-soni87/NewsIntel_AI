
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from backend.services.classifier import classify_news
from backend.services.bert_classifier import classify_news_bert


router = APIRouter(
    prefix="/classify",
    tags=["Classification"]
)


class ClassificationRequest(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=50000
    )

    model: Literal["tfidf", "bert"] = "bert"


@router.post("/")
def classify_article(request: ClassificationRequest):

    try:

        if request.model == "bert":
            result = classify_news_bert(request.text)

        else:
            result = classify_news(request.text)

        return {
            "model": request.model,
            "category": result["category"],
            "confidence": result["confidence"]
        }

    except (TypeError, ValueError) as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
