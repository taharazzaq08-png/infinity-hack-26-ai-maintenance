# AI Maintenance Engineer for Pakistani Factories

The Infinity Hack '26 - AI Track (virtual).

Predicts which machine will fail, shows fleet health as 🟢/🟡/🔴, and (coming) answers
technician questions from machine manuals in English / Roman Urdu with page references,
then raises work orders and alerts automatically.

**Status:** Milestone 1 - failure prediction + health dashboard. Manual Q&A, Urdu,
work orders and alerts are next.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # add your own API keys; never commit .env
```

1. Download the **Microsoft Azure Predictive Maintenance** dataset from Kaggle
   (`arnabbiswas1/microsoft-azure-predictive-maintenance`) and put the five
   `PdM_*.csv` files in `data/raw/`.
2. Train: `python -m src.model.train`  (writes `artifacts/model.json`, `meta.json`, `metrics.json`)
3. Run: `streamlit run app.py`

## How prediction works

- Features per machine-hour: raw sensors (volt, rotate, pressure, vibration), 3h/24h rolling
  mean and std, error counts in the last 24h, hours since last maintenance, machine age.
- Label: the machine fails within the next 24 hours.
- Model: XGBoost, **time-based** train/val/test split (no future leakage). Threshold tuned on
  validation for best F1. Precision / recall / F1 are on the Model Report page.
- Status: 🔴 / 🟡 / 🟢 from the model's risk, **plus** a point-in-time check of the current
  reading against healthy norms (z-score), so a sudden spike in a new reading is flagged even
  though the model mostly learns 24h trends.
- Reasons: XGBoost feature contributions rendered as sentences
  (e.g. "Vibration averaged over last 24h is +26% vs normal").

## Architecture

```
Sensor data -> features -> XGBoost -> 🟢🟡🔴 dashboard (+ z-score anomaly check)
Technician text/voice -> LLM agent -> manual search (page numbers) + repair history   [next]
                                   -> work order + Telegram alert                      [next]
```

## Team

- (add your name)

## Testing without the real dataset

`python scripts/make_synthetic_data.py <dir>` creates **synthetic** data in the same schema
for smoke tests only. Results on it are meaningless; always report metrics from the real data.
