"""Load the saved pipeline and classify a single headline."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import joblib

from src.preprocess import clean_text

MODEL_FILE = Path("models/clickbait_model.joblib")
LABELS = {0: "legitimate", 1: "clickbait"}


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_FILE}. Run `python -m src.train` first."
        )
    return joblib.load(MODEL_FILE)


def predict(headline: str) -> dict:
    model = load_model()
    cleaned = clean_text(headline)
    pred = int(model.predict([cleaned])[0])
    proba = float(model.predict_proba([cleaned])[0][pred])
    return {"label": LABELS[pred], "confidence": round(proba, 4)}


if __name__ == "__main__":
    headline = " ".join(sys.argv[1:]) or "You won't believe what happened next!"
    print(predict(headline))
