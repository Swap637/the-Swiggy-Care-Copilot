# the-Swiggy-Care-Copilot

Customer care copilot built on a synthetic Swiggy orders and support-ticket dataset (`SEED=2604`), combining data cleaning, refund-risk modeling, ticket classification, policy RAG, a memory-enabled agent, and a FastAPI service.

## Results summary

| Part / Component | Metric | Value | Source |
|---|---|---|---|
| Part B Baseline (`model_v1.pkl`, Logistic Regression) | Test ROC-AUC / Test F1 | **0.7842** / **0.3585** | `models/model_registry.md` |
| Part B Champion (`model_v2.pkl`, Tuned XGBoost) | Test ROC-AUC / Test F1 | **0.7603** / **0.4088** | `models/model_registry.md` |
| Part C Classifier (TF-IDF + LogReg) | Macro-F1 | **0.9500** | `src/text.py` |
| Part C Classifier (MiniLM + PyTorch MLP) | Macro-F1 | **0.9779** | `src/text.py` |
| Part D Retriever (Section Chunker, MiniLM) | `hit@1` / `hit@3` | **10/12 (83.3%)** / **11/12 (91.7%)** | `src/rag.py` |
| Part D Retriever (Keyword Baseline) | `hit@1` / `hit@3` | **5/12 (41.7%)** / **8/12 (66.7%)** | `src/rag.py` |

## Model card
- **Intended use:** Refund-risk scoring (`POST /predict-risk`), ticket triage (`POST /triage`), and order/policy/memory care answers (`POST /ask`).
- **Data:** Synthetic dataset (`SEED=2604`) under `data/raw/`; not real customer records.
- **Metrics:** Referenced from Part B, Part C, and Part D evaluation reports above. Note: align `RISK_THRESHOLD` in `src/predict.py` (`0.3`) with the threshold saved in `models/model_v2.pkl` (`0.2`) so `/predict-risk` and `predict_refund_risk` agree.
- **Fairness findings (Part B):** Group-level error and risk disparities across cities, tiers, membership levels, and payment modes are tracked in `models/model_registry.md`.
- **Known limitations:** Synthetic training data; deterministic `mock_llm` and local CPU embeddings (`all-MiniLM-L6-v2`); in-memory `sessions` in `app.py` reset on server restart.
- **Human-oversight rule:** Any high-risk refund flag, policy exception, payment dispute, or unresolved ticket older than 48 hours must be reviewed by a human specialist before final action.

## Monitoring and retraining

| Signal | Metric | Retraining / Action Trigger |
|---|---|---|
| Refund rate | Rolling 7-day refund share | Shift **greater than 5 percentage points** vs. baseline |
| Delivery delay distribution | Median / p90 `delay_min` | Shift of **20% or more** for 3 consecutive days |
| Ticket category mix | Share per category / confidence | Category shift of **10% or more** or confidence drop |

## Versioning
- **Git:** Code (`src/`, `app.py`), prompts (`prompts/system_prompt.md`), configs, and Markdown reports (`docs/agent_report.md`, `docs/api_log.md`, `README.md`).
- **DVC:** Raw/processed CSVs (`data/raw/`, `data/processed/`) and serialized models (`models/model_v1.pkl`, `models/model_v2.pkl`).
- **Why code alone cannot reproduce a model:** Weights, thresholds, encodings, and class priors depend on the exact training rows and schema in that data snapshot.

## Responsible AI checklist

| # | Item | Status | Evidence / Reason |
|---|---|---|---|
| 1 | Data representativeness | not met | Synthetic data (`SEED=2604`) only; does not represent live customer distributions (`docs/data_audit.md`) |
| 2 | Missing data and outliers handled | met | Cleaned and encoded in `src/data.py`, documented in `docs/data_audit.md` |
| 3 | Bias evaluated on all groups | met | Group-level checks evaluated in Part B (`models/model_registry.md`) |
| 4 | Stability under cross-validation | met | Evaluated during model selection in `src/train.py` (`models/model_registry.md`) |
| 5 | Explainability | met | Agent `trace` (`thought`, `action`, `action_input`, `observation`) and policy citations (`[P01]`–`[P12]`) |
| 6 | Privacy | met | Synthetic dataset; no real PII or credentials committed |
| 7 | Human oversight for high-risk decisions | met | Model card human-oversight rule above |
| 8 | Continuous monitoring | met | Monitoring and retraining triggers table above |