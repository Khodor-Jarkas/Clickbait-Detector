"""Load raw headline files, clean them, merge, and save a processed CSV."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_FILE = PROCESSED_DIR / "headlines.csv"

URL_RE = re.compile(r"http\S+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s\?\!\.\,\']")
WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = NON_ALNUM_RE.sub(" ", text)
    text = WS_RE.sub(" ", text).strip()
    return text


def _load_file(path: Path, label: int) -> pd.DataFrame:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    return pd.DataFrame({"text": lines, "label": label})


def build_dataset() -> pd.DataFrame:
    clickbait = _load_file(RAW_DIR / "clickbait_data", 1)
    legit = _load_file(RAW_DIR / "non_clickbait_data", 0)
    df = pd.concat([clickbait, legit], ignore_index=True)

    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    df.to_csv(PROCESSED_FILE, index=False)
    print(f"Saved {len(df):,} rows -> {PROCESSED_FILE}")
    print(df["label"].value_counts().rename({0: "legitimate", 1: "clickbait"}))


if __name__ == "__main__":
    main()
