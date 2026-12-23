# API Request Log & Batch vs. Real-Time Benchmark

## Server Start-Up Command

python -m uvicorn app:app --reload --port 8000
## Health Check, GET /health — HTTP 200 (49.87 ms), ## Request & Response Logs..., ### POST /predict-risk) and fix Response{ -> Response: 

Health CheckGET /health — HTTP 200 (49.87 ms){
  "status": "ok",
  "model_version": "v2"
}

Request & Response Logs (3 per POST Endpoint, Including 1 Rejection)
POST /predict-risk
Valid — HTTP 200 (145.25 ms)

Request: {"order_id": "ORD000266", "customer_id": "C0861", "actual_delivery_min": 134, "promised_eta_min": 30}

Response:{
  "order_id": "ORD000266",
  "risk_probability": 0.605806,
  "threshold": 0.2,
  "is_high_risk": true
}

Valid — HTTP 200 (25.18 ms)

Request: {"order_id": "ORD000002", "customer_id": "C0973", "actual_delivery_min": 37, "promised_eta_min": 29}

Response{
  "order_id": "ORD000002",
  "risk_probability": 0.066244,
  "threshold": 0.2,
  "is_high_risk": false
}

Invalid (Missing Required Fields) — HTTP 422 (3.15 ms)
Request: {"order_id": "ORD000001"}
Response: Pydantic 422 validation errors listing missing required fields (customer_id, order_date, etc.).

POST /triage
Valid — HTTP 200 (2549.09 ms)
Request: {"ticket_text": "My order was delayed by 50 minutes, I want a refund"}
Response: {"category": "late_delivery", "confidence": 0.5938}

Valid — HTTP 200 (5.01 ms)
Request: {"ticket_text": "Payment failed and money was deducted from my UPI"}
Response: {"category": "payment_failure", "confidence": 0.8424}

Invalid (Empty / Whitespace) — HTTP 422 (4.07 ms)
Request: {"ticket_text": "   "}
Response: {"detail": "ticket_text must not be empty or whitespace."}

POST /ask
Valid (Turn 1, Session demo-1) — HTTP 200 (2759.55 ms)
Request: {"message": "Hi, I am Aarav from Pune. My order ORD000266 was late.", "session_id": "demo-1"}
Response: answer: "Order ORD000266 has delay_min=104, compensation_inr=100 under policy P01. [P01]", 3 trace entries (get_order_details, check_delay_compensation, predict_refund_risk).

Valid (Turn 2, Session demo-1) — HTTP 200 (66.00 ms)
Request: {"message": "Will I get any compensation for it?", "session_id": "demo-1"}
Response: answer: "Order ORD000266 has delay_min=104, compensation_inr=100 under policy P01. [P01]", remembers ORD000266 from session memory.

Invalid (Missing session_id) — HTTP 422 (1.95 ms)
Request: {"message": "Hello"}
Response: Pydantic 422 validation error (loc: ["body", "session_id"], msg: "Field required").

Batch vs. Real-Time Benchmark
Mode	                    Scope        	 Total Time (ms)	      Per-Order Time (ms)
Real-time (predict_one)	 100 orders (avg)    4628.07	              46.2800
Batch (predict_batch)	  4,000 orders	     63.24	                  0.0158
