"""Part F: FastAPI serving layer around predict.py, text.py, and agent.py."""
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket
from src.memory import Memory
from src.agent import run_agent

app = FastAPI(title="Swiggy Care Copilot API", version="v2")

# In-memory session store: one Memory instance per session_id
_SESSIONS: dict[str, Memory] = {}


def _get_session(session_id: str) -> Memory:
    if session_id not in _SESSIONS:
        _SESSIONS[session_id] = Memory()
    return _SESSIONS[session_id]


# --- Pydantic Request Schemas ---
class OrderRiskRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=1)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., min_length=1)
    cuisine_category: str = Field(..., min_length=1)
    membership_level: str = Field(..., min_length=1)
    payment_mode: str = Field(..., min_length=1)
    weather: str = Field(..., min_length=1)
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., ge=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=0, le=5)
    customer_age: float = Field(..., ge=18, le=120)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


# --- Endpoints ---
@app.get("/health")
def health() -> dict[str, str]:
    """Return service status and active model version."""
    return {"status": "ok", "model_version": "v2"}


@app.post("/predict-risk")
def predict_risk_endpoint(payload: OrderRiskRequest) -> dict[str, Any]:
    """Score refund risk for a single cleaned order record."""
    try:
        prob = float(predict_one(payload.model_dump()))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")
    return {
        "order_id": payload.order_id,
        "risk_probability": round(prob, 6),
        "threshold": float(RISK_THRESHOLD),
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


@app.post("/triage")
def triage_endpoint(payload: TriageRequest) -> dict[str, Any]:
    """Classify incoming ticket text into a care category."""
    text = payload.ticket_text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="ticket_text must not be empty or whitespace.")
    category, confidence = classify_ticket(text)
    return {
        "category": category,
        "confidence": round(float(confidence), 4),
    }


@app.post("/ask")
def ask_endpoint(payload: AskRequest) -> dict[str, Any]:
    """Run the care agent for a message using the session's Memory."""
    msg = payload.message.strip()
    sid = payload.session_id.strip()
    if not msg or not sid:
        raise HTTPException(status_code=422, detail="message and session_id must not be empty.")
    session = _get_session(sid)
    result = run_agent(msg, session)
    return {
        "session_id": sid,
        "answer": result["answer"],
        "trace": result["trace"],
    }