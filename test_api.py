import json, time, urllib.request, urllib.error
import pandas as pd

BASE = "http://127.0.0.1:8000"

def post_json(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            status = resp.status
    except urllib.error.HTTPError as e:
        body = json.loads(e.read().decode("utf-8"))
        status = e.code
    ms = (time.perf_counter() - t0) * 1000
    print(f"\n### {path} -> HTTP {status} ({ms:.2f} ms)")
    print("**Request:**\n```json\n" + json.dumps(payload, indent=2) + "\n```")
    print("**Response:**\n```json\n" + json.dumps(body, indent=2) + "\n```")

# 0. GET /health
t0 = time.perf_counter()
with urllib.request.urlopen(f"{BASE}/health") as r:
    print(f"### GET /health -> HTTP {r.status} ({(time.perf_counter()-t0)*1000:.2f} ms)")
    print(json.dumps(json.loads(r.read().decode()), indent=2))

# 1. POST /predict-risk (2 valid, 1 invalid)
df = pd.read_csv("data/processed/orders_clean.csv").drop(columns=["refund_requested"], errors="ignore")
row1 = df[df["order_id"] == "ORD000266"].iloc[0].to_dict()
row2 = df[df["order_id"] == "ORD000002"].iloc[0].to_dict()
post_json("/predict-risk", row1)
post_json("/predict-risk", row2)
post_json("/predict-risk", {"order_id": "ORD000001"})  # invalid: missing required fields

# 2. POST /triage (2 valid, 1 invalid)
post_json("/triage", {"ticket_text": "My order was delayed by 50 minutes, I want a refund"})
post_json("/triage", {"ticket_text": "Payment failed and money was deducted from my UPI"})
post_json("/triage", {"ticket_text": "   "})  # invalid: empty/whitespace

# 3. POST /ask (2 valid in same session, 1 invalid)
post_json("/ask", {"message": "Hi, I am Aarav from Pune. My order ORD000266 was late.", "session_id": "demo-1"})
post_json("/ask", {"message": "Will I get any compensation for it?", "session_id": "demo-1"})
post_json("/ask", {"message": "Hello"})  # invalid: missing session_id
