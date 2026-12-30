
from fastapi import FastAPI

from backend.routes.summarization import router as summarization_router
from backend.routes.classification import router as classification_router


app = FastAPI(
    title="NewsIntel AI",
    description="Intelligent News Classification and Summarization API",
    version="1.0.0"
)

# Register API routes
app.include_router(summarization_router)
app.include_router(classification_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to NewsIntel AI API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "NewsIntel AI"
    }
