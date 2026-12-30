from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from backend.services.summarizer import (
    generate_frequency_summary,
    generate_textrank_summary
)

router = APIRouter(prefix="/summarize", tags=["Summarization"])


class SummarizationRequest(BaseModel):
    text: str = Field(..., min_length=1)
    num_sentences: int = Field(default=3, ge=1)
    method: Literal["frequency", "textrank"] = "frequency"


@router.post("/")
def summarize_news(request: SummarizationRequest):

    try:
        if request.method == "frequency":
            summary = generate_frequency_summary(
                request.text,
                request.num_sentences
            )
        else:
            summary = generate_textrank_summary(
                request.text,
                request.num_sentences
            )

        return {
            "method": request.method,
            "summary": summary,
            "requested_sentences": request.num_sentences
        }

    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
