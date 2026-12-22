# RAG & Policy Retrieval Report (Part D)

## 1. Chunking (`src/rag.py`)

* **Section Chunker (`P01`–`P12`):** **12 chunks** (one per policy section, preserving the policy ID).
* **Fixed-Size Chunker (200 chars):** **15 chunks**.

### Three Mid-Word / Mid-Sentence Fixed-Size Chunks
1. **`F01`:** `' more after the\npromised ETA, the credit is 100 INR. Credits are added automatically within 24\nhours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'` — starts mid-sentence and cuts `payment` in half, severing the refund-method rule from its timing details.
2. **`F03`:** `'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will\neither refund the value of the affected item or arrange a replacement delivery'` — opens mid-word (`aced.`) and ends mid-sentence before stating the customer's preference/resolution clause.
3. **`F05`:** `'und of up to 100 percent of the\naffected item value and the restaurant is flagged for review.\n\n## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the am'` — starts mid-word (`und`) and truncates `amount` mid-word, splitting the reversal timeline away from the deduction rule.

---

## 2. Embeddings & Cosine Similarity

* Both embedding matrices (`all-MiniLM-L6-v2`) were asserted to have **384 columns**.
* Manual `cosine_sim(a, b)` was verified against `sklearn.metrics.pairwise.cosine_similarity` across **20 vector pairs**.
* **Largest absolute difference:** **`3.13e-08`** (well within `1e-6`).

---

## 3. Store & Retrieval Persistence

The section-chunk store is persisted as plain files in `data/processed/`:
* `data/processed/policy_store.json` (chunk ID, original text, vector index)
* `data/processed/policy_vectors.npy` (384-dim embedding matrix)

`retrieve(query, k=3, store=...)` embeds the query with `all-MiniLM-L6-v2`, scores every chunk with `cosine_sim`, and returns the top `k` results in descending score order.

---

## 4. Retrieval Evaluation (12 In-Scope Questions)

| # | Question | Gold | Section Top-1 | Fixed Top-1 | Keyword Top-1 |
|---:|:---|:---|:---|:---|:---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.446) | F04 (MISS) | P04 (2) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.534) | F02 (OK) | P05 (1) |
| 3 | They forgot to include my raita | P03 | P03 (0.308) | F03 (OK) | P01 (0) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.276) | F04 (OK) | P04 (1) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.519) | F05 (OK) | P02 (2) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.551) | F07 (OK) | P01 (1) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.409) | F08 (OK) | P07 (3) |
| 8 | Can I use two coupons together? | P08 | P08 (0.425) | F09 (OK) | P01 (0) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.491) | F10 (OK) | P09 (2) |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.531) | F12 (OK) | P10 (1) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.662) | F07 (MISS) | P11 (4) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.332) | F14 (OK) | P02 (1) |

### Hit@1 and Hit@3 Summary

| Method | Hit@1 | Hit@3 |
|:---|:---|:---|
| Section Chunker (MiniLM) | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-Size Chunker (MiniLM) | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword Baseline | 5/12 (41.7%) | 8/12 (66.7%) |

### Gap & Failure Notes
* **Keyword fails, semantic succeeds:**
  * **Q2:** refund-timeline synonym gap (`bank account`/`cancelling` vs. `refund`)
  * **Q3:** missing-item phrasing gap (`forgot`/`raita` vs. `missing`/`incorrect`)
  * **Q5:** failed-payment phrasing gap (`debited`/`did not go through` vs. `reversed`/`confirmed`)
  * **Q6:** cash-limit phrasing gap (`cash`/`3000 rupee` vs. `Cash on Delivery`/`2000 INR`)
  * **Q8:** coupon-stacking synonym gap (`coupons` vs. `promo code`)
  * **Q10:** app-freeze phrasing gap (`freezes`/`cart` vs. `crashes`/`cache`)
  * **Q12:** escalation phrasing gap (`three days`/`who do I talk to` vs. `48 hours`/`escalated`)
* **Semantic retrieval fails:**
  * **Q1 (`P04` instead of `P01`):** phrasing mentions "after an hour" and "wait," but semantic overlap with `P04`'s delivery/food-complaint wording pulled `P04` ahead of `P01` at rank 1.
  * **Q12 (`P03` instead of `P12`):** "Nobody solved my issue" lacks explicit escalation/48-hour cues and matched `P03`'s care-resolution phrasing more closely.

---

## 5. Prompt & Mock LLM (`src/llm.py`, `prompts/system_prompt.md`)

* `build_prompt(query, chunks, history)` assembles the static instructions from `prompts/system_prompt.md` (with `Goal`, `Context`, `Constraint`, `Format`, and two worked `Example` entries—one citing a policy, one refusing) plus the active query and context chunks.
* `mock_llm(prompt)` deterministically parses the active `Context` block, returns `No policy found for this question.` when marked insufficient, and otherwise answers from the first chunk with its `[TAG]`.

---

## 6. Hallucination Check (`MIN_SCORE = 0.30`)

`MIN_SCORE = 0.30` was chosen from the score separation between out-of-scope queries (`0.0207`–`0.1381`) and most in-scope queries (`0.2763`–`0.6623`).

| # | Scope | Query | Top-1 ID | Top-1 Score | Refused? | Answer |
|---:|:---|:---|:---|---:|:---|:---|
| 1 | In-Scope | My food reached after an hour, do I get anything for the wait? | P04 | 0.4460 | False | ## P04 - Food Quality Complaints Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| 2 | In-Scope | How long until the money is back in my bank account after cancelling? | P02 | 0.5340 | False | ## P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| 3 | In-Scope | They forgot to include my raita | P03 | 0.3080 | False | ## P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| 4 | In-Scope | The biryani was stone cold and soggy when it arrived | P04 | 0.2763 | True | No policy found for this question. |
| 5 | In-Scope | Amount debited from my UPI but the order did not go through | P05 | 0.5190 | False | ## P05 - Failed Payments with Amount Deducted If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] |
| 6 | In-Scope | Can I pay by cash for a 3000 rupee order? | P06 | 0.5507 | False | ## P06 - Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |
| 7 | In-Scope | I changed my mind right after placing the order, any charge? | P07 | 0.4088 | False | ## P07 - Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| 8 | In-Scope | Can I use two coupons together? | P08 | 0.4246 | False | ## P08 - Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |
| 9 | In-Scope | I got a new SIM and need to update my registered number | P09 | 0.4905 | False | ## P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| 10 | In-Scope | The app freezes whenever I open the cart | P10 | 0.5306 | False | ## P10 - App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |
| 11 | In-Scope | Do Gold members pay delivery fee on small orders? | P11 | 0.6623 | False | ## P11 - Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| 12 | In-Scope | Nobody solved my issue for three days, who do I talk to? | P03 | 0.3322 | False | ## P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| 13 | Out-of-Scope | What is the capital of Australia? | P11 | 0.0207 | True | No policy found for this question. |
| 14 | Out-of-Scope | Recommend a good laptop under 60000 rupees | P10 | 0.1381 | True | No policy found for this question. |
| 15 | Out-of-Scope | How do I invest in mutual funds? | P02 | 0.0462 | True | No policy found for this question. |

* **In-scope returning the right policy ID:** **9/12**
* **In-scope wrongly refused at `MIN_SCORE = 0.30`:** **1/12** (Q4)
* **Out-of-scope correctly refused:** **3/3**

---

## 7. RAG vs. Fine-Tuning

Retrieval suits a care policy handbook that changes frequently because updating `policies.md` and re-indexing takes seconds without retraining model weights or risking catastrophic forgetting when delay limits (such as 30 or 60 minutes) or fee caps shift. It also keeps citations auditable so agents can point directly to `P01`–`P12` during live support. Fine-tuning would require repeated compute cycles and fresh regression checks every time a policy threshold is edited. By contrast, **Part B's refund-risk model** (or **Part C's ticket classifier**) is the better tool than retrieval because predicting tabular refund probability from numeric delays, order value, and historical segments—or mapping noisy ticket text to fixed queues—depends on learned statistical boundaries rather than quoting a text document.