# Swiggy Care Copilot

## Overview
This project is a customer-support helper built on fake (synthetic) Swiggy-style orders and support tickets. It is organized into six connected steps:
- **Part A:** Create the sample data, check for mistakes, clean it up, and build useful columns.
- **Part B:** Group customers and train a model to guess which orders are likely to ask for a refund.
- **Part C:** Sort incoming support messages into categories.
- **Part D:** Search the care policy handbook and answer questions using only those rules.
- **Part E:** Run a helper agent that checks orders, remembers past turns, and uses the right tools.
- **Part F:** Serve everything through a local web API, compare batch vs. one-by-one scoring, and document the model.

## Setup
Everything uses free tools and runs on a normal laptop without paid API keys.

```powershell
python -m venv .venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to reproduce
Run these commands in order from the main project folder:

```powershell
# Part A: Make the raw data, clean it, and add features
python src/generate_data.py
python src/data.py
python src/features.py

# Part B: Group customers and train the refund-risk models
python src/segments.py
python src/train.py

# Part C: Train and test the ticket-sorting models
python src/text.py

# Part D: Build the policy search index and test it
python src/rag.py

# Part E: Run the agent checks and sample chats
python src/agent.py

# Part F: Start the local API
python -m uvicorn app:app --reload --port 8000
```

## Repository layout
```text
the-Swiggy-Care-Copilot/
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw/                     # Original generated files (do not edit by hand)
│   └── processed/               # Cleaned tables, segments, and search index files
├── notebooks/                   # Optional scratch work (not graded)
├── src/
│   ├── generate_data.py         # Data generator (fixed seed 2604)
│   ├── data.py                  # Part A: load, audit, clean
│   ├── features.py              # Part A: extra columns/features
│   ├── segments.py              # Part B: customer groups
│   ├── train.py                 # Part B: model training and checks
│   ├── predict.py               # Parts B & F: single and batch scoring
│   ├── text.py                  # Part C: text cleaning and classifiers
│   ├── rag.py                   # Part D: policy chunks and search
│   ├── llm.py                   # Part D: prompt builder and mock reply helper
│   ├── tools.py                 # Part E: order, delay, risk, and policy tools
│   ├── memory.py                # Part E: chat memory and recall
│   └── agent.py                 # Part E: step-by-step agent loop
├── models/
│   ├── segmenter.pkl
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   ├── ticket_tfidf_v1.pkl
│   ├── ticket_mlp_v1.pt
│   └── model_registry.md
├── prompts/
│   └── system_prompt.md
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── modelling_report.md
    ├── text_report.md
    ├── rag_report.md
    ├── agent_report.md
    └── api_log.md
```

## Versions used
Exact package versions installed in the test environment:

| Package | Version |
|---|---|
| `numpy` | 2.5.5 |
| `pandas` | 3.1.2 |
| `scikit-learn` | 1.10.0 |
| `xgboost` | 3.4.1 |
| `torch` | 2.16.0 |
| `sentence-transformers` | 6.3.0 |
| `fastapi` | 0.168.3 |
| `uvicorn` | 0.58.0 |
| `joblib` | 1.6.0 |
| `nltk` | 3.10.4 |
| `pydantic` | 2.14.4 |
| `tabulate` | 0.10.0 |

## Results summary

| Part / Component | Metric | Value | Source |
|---|---|---|---|
| Part B Baseline (`model_v1.pkl`, Logistic Regression) | Test ROC-AUC / Test F1 | 0.7842 / 0.3585 | `models/model_registry.md` |
| Part B Champion (`model_v2.pkl`, Tuned XGBoost) | Test ROC-AUC / Test F1 | 0.7603 / 0.4088 | `models/model_registry.md` |
| Part C Classifier (TF-IDF + LogReg) | Macro-F1 | 0.9500 | `src/text.py` |
| Part C Classifier (MiniLM + PyTorch MLP) | Macro-F1 | 0.9779 | `src/text.py` |
| Part D Retriever (Section Chunker, MiniLM) | `hit@1` / `hit@3` | 10/12 (83.3%) / 11/12 (91.7%) | `src/rag.py` |
| Part D Retriever (Keyword Baseline) | `hit@1` / `hit@3` | 5/12 (41.7%) / 8/12 (66.7%) | `src/rag.py` |

## Model card
- **What it is for:** Flagging risky orders (`/predict-risk`), sorting support tickets (`/triage`), and answering order or policy questions (`/ask`).
- **Data:** Fake data generated with seed `2604` in `data/raw/`—no real customers.
- **Scores:** See the table above. Note: `src/predict.py` currently uses `0.2` as the cutoff while `model_v2.pkl` / the agent log showed `0.2`, so align them before relying on both in production.
- **Fairness check:** Group differences across cities, tiers, membership levels, and payment types are recorded in `models/model_registry.md`.
- **Limits:** Synthetic training data, rule-based mock replies, local CPU text embeddings, and chat sessions stored in memory (cleared on restart).
- **Human sign-off:** A person must review high-risk refund flags, policy exceptions, payment disputes, and tickets open longer than 48 hours.

## Monitoring and retraining

| What we watch | How we measure it | When to act or retrain |
|---|---|---|
| Refund rate | Share of orders refunded over 7 days | Moves by more than 5 percentage points vs. baseline |
| Delivery delays | Median / 90th-percentile delay minutes | Shifts by 20% or more for 3 days in a row |
| Ticket mix | Share per category and model confidence | Category shifts by 10% or more, or confidence drops |

## Versioning
- **Git:** Source code (`src/`, `app.py`), prompts, configs, and Markdown notes (`README.md`, `docs/*.md`).
- **DVC / data storage:** Raw and cleaned CSV files plus saved model files (`.pkl`, `.pt`).
- **Why code alone is not enough:** A trained model bakes in patterns, thresholds, and class balance from the exact snapshot of data it saw; retraining on different rows changes the result.

## Responsible AI checklist

| # | Item | Status | Notes |
|---|---|---|---|
| 1 | Data represents real life | not met | Fake data only (`SEED=2604`); see `docs/data_audit.md` |
| 2 | Missing values and outliers handled | met | Handled in `src/data.py` and noted in `docs/data_audit.md` |
| 3 | Fairness checked across groups | met | Checked in Part B (`models/model_registry.md`) |
| 4 | Stable across cross-validation | met | Checked during training in `src/train.py` |
| 5 | Easy to follow / explain | met | Agent steps (`trace`) and policy tags (`[P01]`–`[P12]`) are logged |
| 6 | Privacy | met | Synthetic data only; no real personal info or keys |
| 7 | Human review for risky cases | met | Covered by the human sign-off rule above |
| 8 | Ongoing monitoring | met | Covered by the monitoring table above |
