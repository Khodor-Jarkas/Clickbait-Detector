"""Train a TF-IDF + Logistic Regression pipeline and persist it."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.evaluate import report_metrics

PROCESSED_FILE = Path("data/processed/headlines.csv")
MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "clickbait_model.joblib"

RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    token_pattern=r"\b\w+\b",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=4.0,
                    max_iter=1000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def main() -> None:
    df = pd.read_csv(PROCESSED_FILE)
    X, y = df["text"].astype(str).values, df["label"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    print("=== Test set evaluation ===")
    report_metrics(pipe, X_test, y_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_FILE)
    print(f"Model saved -> {MODEL_FILE}")


if __name__ == "__main__":
    main()
