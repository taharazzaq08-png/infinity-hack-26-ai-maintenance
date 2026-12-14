# AI Maintenance Engineer for Pakistani Factories

**The Infinity Hack '26 — AI Track (Virtual Hackathon)**

🔗 **Live Demo:** https://ai-maintenance-engineer.streamlit.app/

🎬 **Demo Video (3 min):** https://drive.google.com/file/d/1d3hdmHK5GMGniJ_1EkArdRZJN-OegR_V/view?usp=sharing

An AI maintenance engineer that predicts which machine will fail within 24 hours, tells floor technicians how to fix it in **English, Roman Urdu, or Urdu** (text or voice) with exact manual page numbers and past repair history, and automatically creates work orders and Telegram alerts.

---

## Features Implemented (Levels 1, 2 & 3)

- **Failure Prediction & Health Dashboard (🟢 / 🟡 / 🔴):**
  - XGBoost classifier trained on the **Microsoft Azure Predictive Maintenance** dataset (100 machines, 1 year of hourly telemetry, errors, maintenance, and failure logs) with a strict **time-based train/val/test split** (no future leakage).
  - Combined with a point-in-time **z-score spike check** so sudden anomalies in single readings are caught immediately alongside 24h trends.
  - Human-readable **SHAP-style feature contribution reasons** (e.g., `"Vibration averaged over last 24h is +26% vs normal"`).
  - Interactive single-reading scorer and CSV batch scorer for live testing.
- **Manual RAG & Multilingual Voice/Text Q&A (`Ask the Engineer`):**
  - PDF manual ingestion via PyMuPDF (`manuals/weg_motor_manual.pdf`) with PDF + printed page tracking.
  - Hybrid word + character n-gram TF-IDF search with fault-table boosting and page-citation verification (never invents page numbers).
  - **English, Roman Urdu, and Urdu script** support with offline Roman Urdu glossary fallback and dual LLM providers (**Gemini** primary + **Groq** automatic fallback).
  - **Voice input** via Streamlit audio recording + **Groq Whisper (`whisper-large-v3`)**.
- **Repair History Search:**
  - Searches past error logs (`PdM_errors.csv`), component replacements (`PdM_maint.csv`), failure records (`PdM_failures.csv`), and saved SQLite work orders (`work_orders.db`), correlating errors with components replaced within 48 hours.
- **Automated Work Orders & Telegram Alerts:**
  - Turning 🔴 automatically creates a deduplicated SQLite work order (`WO-XXXX`), assigns the least-loaded technician (`technicians.json`), attaches manual repair steps, and sends a formatted **Telegram alert** to the supervisor.
- **Role-Based Views:**
  - 🔧 **Floor Technician:** `Ask the Engineer` (voice/text) + `My Work Orders`
  - 🧑‍💼 **Maintenance Supervisor:** `Machine Health` dashboard + `Work Orders & Alerts` + `Ask the Engineer`
  - 📈 **Plant Manager:** Read-only `Plant Overview` + `Prediction Accuracy` report

---

## Model Performance (Held-Out Future Test Set)

- **Row-level (`artifacts/metrics.json`, 131,500 test rows):**
  - Precision: **97.6%** | Recall: **99.5%** | F1: **98.5%** | ROC-AUC: **0.99997**
- **Event-level (`artifacts/event_report.json`, 102 test failures):**
  - Warned at least 12h before failure: **100%**
  - Median warning lead time: **23.0 hours**
  - False alarms: **0.13 episodes per machine per month**

---

## Architecture

```text
Telemetry / Errors / Maint ──► Feature Engineering (3h/24h stats, 24h error counts, maint age)
                                       │
                                       ▼
                        XGBoost + Z-Score Anomaly Check ──► 🟢🟡🔴 Dashboard + Explanations
                                       │
                                       ▼ (on 🔴 / 🟡)
                     Auto Work Order (SQLite) + Telegram Alert (on 🔴)

Technician Voice / Text ──► Groq Whisper (voice) ──► Language & Intent Router (Gemini / Groq)
                                                           │
                       ┌───────────────────────────────────┴───────────────────────────────────┐
                       ▼                                                                       ▼
         Manual Search (TF-IDF + Fault Boost)                            Repair History (Errors, Maint, Failures, WOs)
                       └───────────────────────────────────┬───────────────────────────────────┘
                                                           ▼
                        Grounded LLM Answer (English / Roman Urdu / Urdu) + [PDF p.X] + [Repair History]
```

---

## Setup & Running Locally

```bash
pip install -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY, GROQ_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
streamlit run app.py
```

- **Tests:** `python -m pytest -v` (74+ unit/lint tests covering auth guards, LLM fallback, RAG citations, voice/history, work orders, and Telegram alerts).
- **Retraining on the full Kaggle dataset** (`arnabbiswas1/microsoft-azure-predictive-maintenance` in `data/raw/`):
  ```bash
  python -m src.model.train
  python -m src.model.evaluate_events
  python -m src.rag.ingest
  python -m scripts.make_snapshot   # refreshes lightweight data/snapshot/ for cloud deployment
  ```

### Deploying to Streamlit Community Cloud
Live at **https://ai-maintenance-engineer.streamlit.app/**.
The repository includes pre-trained artifacts (`artifacts/`), the loaded motor manual (`manuals/`), and a `<1 MB` fleet snapshot (`data/snapshot/`) used automatically when the 76 MB `data/raw/PdM_telemetry.csv` is absent:
1. Push this repo to GitHub (`.env` and `data/raw/*.csv` are gitignored).
2. On [share.streamlit.io](https://share.streamlit.io), select your repo, branch `main`, and main file `app.py`.
3. Add your keys under **App settings → Secrets**:
   ```toml
   GEMINI_API_KEY = "..."
   GROQ_API_KEY = "..."
   TELEGRAM_BOT_TOKEN = "..."
   TELEGRAM_CHAT_ID = "..."
   ```

---

## Limitations

We would rather state these plainly than have them found in a live test.

- **Simulated data, not a real plant.** The model is trained and tested on the public Microsoft Azure Predictive Maintenance dataset (100 simulated machines). The metrics above show it works on that data; a real factory would need retraining and recalibration on its own telemetry.
- **The model leans on error logs.** Feature importance is dominated by 24h error counts and hours since maintenance. Sensor readings (voltage, rotation, pressure, vibration) contribute much less, so a machine with a bad sensor value but a clean error log is caught mainly by the z-score spike check, not by XGBoost.
- **Lead time is capped by the 24h window.** The 23.0h median warning lead time is close to the maximum possible for a 24h prediction horizon, so it should not be read as "warns a day in advance in every case". Event-level results come from 102 test failures, a small sample.
- **One manual.** Manual Q&A is built on a single document (WEG motor troubleshooting guide). Questions about other equipment return "not in the manual" rather than a guess.
- **Keyword-style retrieval.** Search uses TF-IDF (word and character n-grams) with a fault-table boost, not embeddings, so heavily paraphrased questions can miss the right page. Roman Urdu relies on an LLM plus a small built-in glossary as fallback, so unusual spellings or slang can be misread.
- **Depends on external APIs.** Answers need a Gemini or Groq key, voice needs Groq Whisper, and alerts need a Telegram bot. Without keys the dashboard and prediction still work, but chat, voice and alerts do not. Urdu speech recognition accuracy varies with accent and background noise.
- **Demo-level login.** Role selection is one click with no passwords. Server-side checks stop a role from opening another role's pages, but this is not production authentication.
- **Work orders are not durable on the free cloud tier.** They are stored in a local SQLite file, which resets when Streamlit Community Cloud restarts the app. A production version would use a managed database.
- **Static fleet snapshot online.** The deployed app uses a small snapshot of the dataset; new readings come from the single-reading scorer or CSV upload, not from live machine feeds.

---

## Team

- **Taha Razzaq** (Solo participant)
