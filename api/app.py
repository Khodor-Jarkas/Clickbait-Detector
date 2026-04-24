"""FastAPI backend exposing POST /predict for clickbait classification."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.predict import load_model, predict

app = FastAPI(
    title="Clickbait Detector",
    description="Classify a headline as clickbait or legitimate.",
    version="1.0.0",
)

# Open CORS so a browser extension or local UI can call the endpoint.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    headline: str = Field(..., min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    label: str
    confidence: float


@app.on_event("startup")
def _warm_model() -> None:
    load_model()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest) -> PredictResponse:
    headline = req.headline.strip()
    if not headline:
        raise HTTPException(status_code=400, detail="Headline must not be empty.")
    result = predict(headline)
    return PredictResponse(**result)
