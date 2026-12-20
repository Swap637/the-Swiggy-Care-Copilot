# Project

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py   # writes data/raw/
```

## Layout
- `data/raw/` – orders.csv, tickets.csv, policies.md (never edit by hand)
- `data/processed/` – all derived files
- `src/` – pipeline code (Parts A–F)
- `models/` – serialized models + `model_registry.md`
- `prompts/` – system prompt
- `docs/` – per-part reports
- `app.py` – Part F (API/app)

## Run
```bash
python app.py
```
# the-Swiggy-Care-Copilot
the Swiggy Care Copilot (CAPSTONE Project )
