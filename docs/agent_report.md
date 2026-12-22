# Care Agent Report (Part E)

## 1. Agent Rule Table (`src/agent.py`)

| Condition / Signal | Tools Planned | Notes |
|---|---|---|
| Empty / whitespace-only message | None (refuse) | No tool called; polite refusal |
| Malformed order ID (not matching `^ORD\d{6}$`) | None (refuse) | No tool called; polite refusal |
| Well-formed order ID + `get_order_details` error | `get_order_details` only | Stops before compensation/risk tools; polite refusal |
| Effective order ID + lateness signal (`is_lateness_q` or `late_delivery`) | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | Uses explicit ID or remembered `last_order_id` |
| Effective order ID + non-lateness risk category (`refund_status`, `wrong_or_missing_item`, `food_quality`) | `get_order_details`, `predict_refund_risk` | Skips `check_delay_compensation` |
| Policy query (`is_policy_q` and not `is_memory_q`) | `search_policy` | Retrieves top-3 policy chunks from Part D store |
| Memory question (`is_memory_q`) | None (uses `Memory`) | Places `[MEMORY]` chunk first with key facts + recalled turns |

---

## 2. Validation Behaviour

1. **Empty / whitespace message (`"   "`):** Refused politely with **no tool called** (`tools_called=[]`).
2. **Malformed order ID (`"Where is ORD00026?"`):** Rejected politely with **no tool called** (`tools_called=[]`).
3. **Unknown well-formed order ID (`"ORD999999 never reached me"`):** Called `get_order_details` **once**, received the not-found error, called no other tool, and returned a polite refusal.

---

## 3. Scripted 12-Turn Session Transcript

| Turn | User Message | Tools Called | Buffer Tokens | Older Dropped? | Answer |
|---:|:---|:---|---:|:---|:---|
| 1 | Hi, I am Aarav from Pune. | `[]` | 7 | False | Customer name: Aarav; last_order_id: none. [MEMORY] |
| 2 | My order ORD000266 was very late. | `['get_order_details', 'check_delay_compensation', 'predict_refund_risk']` | 21 | False | Order ORD000266 has delay_min=104, compensation_inr=100 under policy P01. [P01] |
| 3 | Will I get any compensation for it? | `['get_order_details', 'check_delay_compensation', 'predict_refund_risk']` | 39 | False | Order ORD000266 has delay_min=104, compensation_inr=100 under policy P01. [P01] |
| 4 | Also what is the refund timeline for UPI? | `['search_policy']` | 58 | False | ## P02 - Refund Timelines ... [P02] |
| 5 | Can I use two promo codes next time? | `['search_policy']` | 118 | False | ## P08 - Promo Codes and Discounts ... [P08] |
| 6 | How do I change my registered mobile number? | `['search_policy']` | 148 | True | ## P09 - Account and Mobile Number Changes ... [P09] |
| 7 | Do Gold members get free delivery? | `['search_policy']` | 103 | True | ## P11 - Gold Membership Benefits ... [P11] |
| 8 | The app freezes on the cart page. | `['search_policy']` | 150 | True | ## P10 - App Problems ... [P10] |
| 9 | What is the cancellation fee after the restaurant accepts? | `['search_policy']` | 147 | True | ## P07 - Order Cancellation ... [P07] |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | `['search_policy']` | 118 | True | ## P06 - Cash on Delivery Rules ... [P06] |
| 11 | Remind me which order I complained about and what is my name? | `[]` | 122 | True | Customer name: Aarav; remembered order: ORD000266 (recalled turn 11, similarity 1.000). Earlier question context: Remind me which order I complained about and what is my name? [MEMORY] |
| 12 | What did I ask earlier about changing my number? | `[]` | 150 | True | Customer name: Aarav; remembered order: ORD000266 (recalled turn 12, similarity 1.000). Earlier question context: What did I ask earlier about changing my number? [MEMORY] |

### Memory Components Used
* **Turn 3 (remembered order without explicit ID):** Supplied by **Key Facts** (`last_order_id="ORD000266"`), resolving `delay_min=104` and `compensation_inr=100` under `P01`.
* **Turn 11 (order + name after buffer drops):** Supplied by **Key Facts** (`name="Aarav"`, `last_order_id="ORD000266"`) after older turns were dropped from the 150-token buffer view (`dropped=True` from Turn 6 onward).
* **Turn 12 (earlier mobile-number question):** Supplied by **Vector Memory** recall (`[(12, 1.0), (6, 0.5552)]`), where **Turn 6** (`"How do I change my registered mobile number?"`) is the highest-scoring prior turn at similarity **0.5552** (excluding the current turn's self-match at 1.0).

---

## 4. Scenario Evaluation (Fresh Session Each)

| # | Scenario Message | Tools Called | Compensation | Matches Expected? |
|---:|:---|:---|---:|:---|
| 1 | ORD000266 was delivered so late, what do I get? (promised 30, actual 134 minutes) | `['get_order_details', 'check_delay_compensation', 'predict_refund_risk']` | INR 100 | Yes (delay 104, INR 100, P01) |
| 2 | Order ORD000047 arrived late (promised 41, actual 99) | `['get_order_details', 'check_delay_compensation', 'predict_refund_risk']` | INR 50 | Yes (delay 58, INR 50, P01) |
| 3 | ORD000009 reached after a long wait (promised 37, actual 67) | `['get_order_details', 'check_delay_compensation', 'predict_refund_risk']` | INR 50 | Yes (delay 30, INR 50, P01) |
| 4 | ORD000001 was a bit late (promised 31, actual 60) | `['get_order_details', 'check_delay_compensation', 'predict_refund_risk']` | INR 0 | Yes (delay 29, INR 0, P01) |
| 5 | ORD000002 was fine, just checking the status (promised 29, actual 37) | `['get_order_details', 'predict_refund_risk']` | N/A | Yes (delay 8, no compensation call) |
| 6 | ORD999999 never reached me | `['get_order_details']` | N/A | Yes (not-found error + polite refusal) |
| 7 | Where is ORD00026? | `[]` | N/A | Yes (malformed ID rejected, no tools) |
| 8 | How long does a card refund take? | `['search_policy']` | N/A | Yes (P02 cited) |

---

## 5. Single Agent vs. Several Agents

A single agent is the right fit here because care routing, order lookups, P01 delay math, policy retrieval, and session memory share one deterministic control loop with low coordination overhead and easy auditability. Splitting into multiple agents would be worthwhile if latency SLAs, security boundaries, or model choices diverge—for example, a **Triage/Router Agent** (passes `{intent, order_id, valid_id}`), an **Order & Risk Agent** (passes `{order_details, compensation, risk_score}`), a **Policy RAG Agent** (passes `{cited_chunks}`), and a **Response/Memory Agent** (formats the final reply and updates session memory).