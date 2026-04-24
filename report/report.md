# Clickbait Detector — Technical Report

**Author:** Khodor El Jarkas
**Repository:** https://github.com/Khodor-Jarkas/Clickbait-Detector

---

## 1. Introduction

### Problem
Online news and social feeds are flooded with sensationalized headlines whose
primary purpose is to drive clicks rather than inform. These "clickbait"
headlines waste reader time, distort attention, and often misrepresent the
underlying content.

### Motivation
A lightweight, automatic classifier that flags clickbait at read-time helps
users make better decisions about what to open, and can be embedded into
browsers, aggregators, or content-moderation pipelines.

### Objective
Build a minimal, production-ready system that, given a single news headline,
returns a binary label (`clickbait` / `legitimate`) and a confidence score,
exposed via a simple HTTP API and a browser extension.

---

## 2. Methodology

### Dataset
Chakraborty et al. (2016) clickbait corpus: 16,000 clickbait headlines (from
BuzzFeed, Upworthy, ViralNova, etc.) and 16,000 legitimate headlines (from
WikiNews, NYT, The Guardian, The Hindu). Balanced, English, ~32k rows total.

### Preprocessing
1. Load both label files, tag as 1 (clickbait) / 0 (legitimate).
2. Drop empty lines and exact duplicates.
3. Lowercase; strip URLs; remove non-alphanumeric characters except basic
   punctuation; collapse whitespace.
4. Shuffle with fixed seed (42); save to `data/processed/headlines.csv`.
5. Stratified 80/20 train/test split.

### Feature Extraction
TF-IDF vectorizer with word n-grams (1–2), `min_df=2`, `max_df=0.95`, and
sublinear term-frequency scaling. Tokenization via `\b\w+\b`.

### Model
Logistic Regression (`C=4.0`, `class_weight="balanced"`, `liblinear` solver).
Chosen over Naive Bayes because TF-IDF features on short text work better with
margin-based linear models, and over SVM because LogReg yields calibrated
probabilities directly (needed for the confidence score).

### Persistence & Serving
Entire sklearn `Pipeline` (vectorizer + classifier) serialized with joblib to
`models/clickbait_model.joblib`. A FastAPI app loads the model once at startup
and exposes `POST /predict`.

---

## 3. Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.9714 |
| Precision | 0.9678 |
| Recall    | 0.9753 |
| F1        | 0.9715 |

Confusion matrix (test set, 6,400 examples):

|                     | Pred legitimate | Pred clickbait |
|---------------------|-----------------|----------------|
| **True legitimate** | 3094            | 106            |
| **True clickbait**  | 77              | 3123           |

### Analysis
- Balanced precision/recall — the model does not systematically over- or
  under-flag clickbait.
- Most discriminative features are bigrams: second-person pronouns
  ("you won't", "you'll never"), numeric + noun patterns ("7 things",
  "21 reasons"), and superlatives ("the best", "will shock you").
- False positives cluster around legitimate editorial headlines that mimic
  clickbait phrasing (soft news, op-eds).
- False negatives are short, neutral clickbait that lacks lexical tells — the
  main class this model misses.

---

## 4. Limitations & Improvements

### Limitations
- **English-only**: trained on English-language sources; non-English or
  code-switched headlines are out of distribution.
- **Lexical bias**: the model keys on surface features (word choice,
  punctuation). Rephrased clickbait that avoids typical cue words can slip
  through.
- **Dataset age**: Chakraborty (2016) predates many contemporary clickbait
  patterns (TikTok-era phrasings, AI-generated SEO titles).
- **Binary framing**: real headlines exist on a spectrum (informative,
  suggestive, sensational, misleading) — a single binary label is coarse.

### Improvements
- **Transformer fine-tune** (DistilBERT / MiniLM) for semantic generalization
  beyond lexical features — at higher serving cost.
- **Multilingual model** (e.g., XLM-R) trained on additional labeled sets.
- **Active learning loop**: have the extension collect low-confidence
  predictions (with consent) and re-train periodically.
- **Calibration**: apply Platt scaling or isotonic regression to sharpen the
  confidence score.
- **Multi-label extension**: "sensational", "misleading", "listicle",
  "question-bait" as separate heads for finer-grained feedback to the reader.

---

## 5. Reproducibility

```bash
pip install -r requirements.txt

curl -L -o data/raw/clickbait_data \
  https://raw.githubusercontent.com/bhargaviparanjape/clickbait/master/dataset/clickbait_data
curl -L -o data/raw/non_clickbait_data \
  https://raw.githubusercontent.com/bhargaviparanjape/clickbait/master/dataset/non_clickbait_data

python -m src.preprocess
python -m src.train
uvicorn api.app:app --port 8000
```

All random seeds are fixed (`random_state=42`) so runs are deterministic.
