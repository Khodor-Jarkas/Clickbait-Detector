# Clickbait Detector

Classify a news headline as **clickbait** or **legitimate** using TF-IDF +
Logistic Regression. Ships with a FastAPI backend and a Chrome (MV3) extension.

**Repo:** https://github.com/Khodor-Jarkas/Clickbait-Detector

## Quickstart

```bash
pip install -r requirements.txt

# Download dataset
curl -L -o data/raw/clickbait_data \
  https://raw.githubusercontent.com/bhargaviparanjape/clickbait/master/dataset/clickbait_data
curl -L -o data/raw/non_clickbait_data \
  https://raw.githubusercontent.com/bhargaviparanjape/clickbait/master/dataset/non_clickbait_data

# Train
python -m src.preprocess
python -m src.train

# Serve
uvicorn api.app:app --port 8000
```

## Predict

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"headline":"You will not believe what happened next"}'
# {"label":"clickbait","confidence":0.97}
```

## Browser Extension
Load the `extension/` folder as an unpacked extension in `chrome://extensions`
with Developer mode enabled. The popup classifies the active tab's headline.

## Layout
- `src/` — preprocess, train, evaluate, predict
- `api/` — FastAPI app
- `extension/` — MV3 browser extension
- `report/` — technical report & results
- `slides/` — presentation outline

## Results
Accuracy **0.971**, F1 **0.972** on the Chakraborty (2016) test split.
See [report/report.md](report/report.md) for details.
