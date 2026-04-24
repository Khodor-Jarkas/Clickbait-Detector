# Results & Evaluation

Model: TF-IDF (word n-grams 1–2, min_df=2, sublinear TF) + Logistic Regression
(C=4.0, class_weight="balanced", liblinear).
Dataset: Chakraborty et al. (2016) — 32k headlines, balanced.
Split: 80/20 stratified, `random_state=42`.

## Metrics (test set, 20%)

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.9714 |
| Precision | 0.9678 |
| Recall    | 0.9753 |
| F1        | 0.9715 |

## Confusion Matrix

|                    | Pred legitimate | Pred clickbait |
|--------------------|-----------------|----------------|
| **True legitimate** | 3094            | 106            |
| **True clickbait**  | 77              | 3123           |

## Short Analysis

- The model is well-balanced: precision and recall within 1 point of each other,
  so it neither over-flags nor under-flags clickbait.
- TF-IDF bigrams capture the strongest clickbait signals — second-person
  pronouns ("you won't"), numerals + nouns ("7 things", "21 reasons"),
  superlatives ("the best", "will shock"), and listicle cues.
- False positives are mostly legitimate headlines that mimic clickbait phrasing
  ("Top scientists warn…"). False negatives are short, neutral-sounding
  clickbait that lacks lexical tells.
- The confidence score is the model's predicted probability for the chosen class;
  low-confidence predictions (<0.6) are a useful signal for the UI to surface
  "uncertain" rather than a hard label.
