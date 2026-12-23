=== 1. VALIDATION CASES ===
[Empty] tools=[] | answer=Please provide a message so I can help with your order or care policy question.
[Malformed] tools=[] | answer=The order ID 'ORD00026' is not valid. Please share a valid order ID in the format ORD followed by 6 digits (for example, ORD000266).
[Missing] tools=['get_order_details'] | answer=I could not find order ORD999999 in our records, so I cannot check compensation or refund risk. Please double-check the order ID.

=== 2. 12-TURN SCRIPTED SESSION ===

Turn 1: Hi, I am Aarav from Pune.
  Answer : Customer name: Aarav; last_order_id: none. [MEMORY]
  Tools  : []
  Tokens : 6/150 | Dropped: False | Recalled: []

Turn 2: My order ORD000266 was very late.
  Answer : Order ORD000266 has delay_min=104, compensation_inr=100 under policy P01. [P01]
  Tools  : ['get_order_details', 'check_delay_compensation', 'predict_refund_risk']
  Tokens : 18/150 | Dropped: False | Recalled: [(1, 0.1524)]

Turn 3: Will I get any compensation for it?
  Answer : Order ORD000266 has delay_min=104, compensation_inr=100 under policy P01. [P01]
  Tools  : ['get_order_details', 'check_delay_compensation', 'predict_refund_risk']
  Tokens : 34/150 | Dropped: False | Recalled: [(2, 0.1132), (1, 0.0451)]

Turn 4: Also what is the refund timeline for UPI?
  Answer : ## P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
  Tools  : ['search_policy']
  Tokens : 51/150 | Dropped: False | Recalled: [(2, 0.2707), (3, 0.2178)]

Turn 5: Can I use two promo codes next time?
  Answer : ## P08 - Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
  Tools  : ['search_policy']
  Tokens : 109/150 | Dropped: False | Recalled: [(2, 0.2399), (3, 0.1533)]

Turn 6: How do I change my registered mobile number?
  Answer : ## P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
  Tools  : ['search_policy']
  Tokens : 145/150 | Dropped: True | Recalled: [(5, 0.2203), (2, 0.1347)]

Turn 7: Do Gold members get free delivery?
  Answer : ## P11 - Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
  Tools  : ['search_policy']
  Tokens : 148/150 | Dropped: True | Recalled: [(2, 0.1921), (3, 0.1879)]

Turn 8: The app freezes on the cart page.
  Answer : ## P10 - App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
  Tools  : ['search_policy']
  Tokens : 143/150 | Dropped: True | Recalled: [(2, 0.1882), (7, 0.1296)]

Turn 9: What is the cancellation fee after the restaurant accepts?
  Answer : ## P07 - Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
  Tools  : ['search_policy']
  Tokens : 149/150 | Dropped: True | Recalled: [(4, 0.3241), (7, 0.3065)]

Turn 10: Is Cash on Delivery allowed for a 2500 rupee order?
  Answer : ## P06 - Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
  Tools  : ['search_policy']
  Tokens : 113/150 | Dropped: True | Recalled: [(7, 0.42), (9, 0.2303)]

Turn 11: Remind me which order I complained about and what is my name?
  Answer : Customer name: Aarav; remembered order: ORD000266 (recalled turn 2, similarity 0.492). Earlier question context: My order ORD000266 was very late. [MEMORY]
  Tools  : []
  Tokens : 117/150 | Dropped: True | Recalled: [(2, 0.4922), (3, 0.188)]

Turn 12: What did I ask earlier about changing my number?
  Answer : Customer name: Aarav; remembered order: ORD000266 (recalled turn 6, similarity 0.555). Earlier question context: How do I change my registered mobile number? [MEMORY]
  Tools  : []
  Tokens : 147/150 | Dropped: True | Recalled: [(6, 0.5552), (11, 0.3059)]

=== 3. 8 SCENARIOS ===
Scenario 1: tools=['get_order_details', 'check_delay_compensation', 'predict_refund_risk'] | answer=Order ORD000266 has delay_min=104, compensation_inr=100 under policy P01. [P01]
Scenario 2: tools=['get_order_details', 'check_delay_compensation', 'predict_refund_risk'] | answer=Order ORD000047 has delay_min=58, compensation_inr=50 under policy P01. [P01]
Scenario 3: tools=['get_order_details', 'check_delay_compensation', 'predict_refund_risk'] | answer=Order ORD000009 has delay_min=30, compensation_inr=50 under policy P01. [P01]
Scenario 4: tools=['get_order_details', 'check_delay_compensation', 'predict_refund_risk'] | answer=Order ORD000001 has delay_min=29, compensation_inr=0 under policy P01. [P01]
Scenario 5: tools=['get_order_details', 'check_delay_compensation', 'predict_refund_risk'] | answer=Order ORD000002 has delay_min=8, compensation_inr=0 under policy P01. [P01]
Scenario 6: tools=['get_order_details'] | answer=I could not find order ORD999999 in our records, so I cannot check compensation or refund risk. Please double-check the order ID.
Scenario 7: tools=[] | answer=The order ID 'ORD00026' is not valid. Please share a valid order ID in the format ORD followed by 6 digits (for example, ORD000266).
Scenario 8: tools=['search_policy'] | answer=## P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]


ConditionValidation / TriggerTools Called (in order)Response / Memory BehaviorEmpty or whitespace-only messagenot strippedNone (action: "none")Polite refusal asking for a message; not added to memory.Malformed order IDMatches \bORD[A-Za-z0-9]+\b but fails ^ORD\d{6}$ (e.g., ORD00026)None (action: "none")Polite refusal requesting ORD + 6 digits; turn recorded in memory.Well-formed order ID not in datasetget_order_details returns {"error": ...} (e.g., ORD999999)get_order_details onlyStops immediately before calling any other tool; returns polite not-found refusal.Valid effective_order_id (in message, or remembered last_order_id when lateness keywords/class match)ORD\d{6} found in message, or is_lateness_q is True with last_order_id in memoryget_order_details, check_delay_compensation (+ predict_refund_risk if is_lateness_q or category is refund_status, wrong_or_missing_item, or food_quality)Formats delay and INR compensation under [P01].Policy question (not a memory question)Matches _POLICY_WORDS_RE, or no order ID with confidence >= 0.6 in refund_status / wrong_or_missing_item / food_quality / app_or_accountsearch_policyRetrieves top-3 policy chunks and answers grounded in the top policy chunk (e.g., [P02], [P06]–[P11]).Memory / recall questionMatches _MEMORY_RE (remind me, my name, which order, what did i ask, earlier, remember)NonePlaces key_facts + vector-memory recall(k=2) (executed before adding the current user turn) first in Context, tagged [MEMORY].General / greeting (no rule matched)e.g., "Hi, I am Aarav from Pune."NoneFalls back to [MEMORY] summary of key_facts (name, last_order_id).

Why We Used One Agent (Instead of Many)
We used a single agent here because all four tools (looking up an order, checking delay compensation, predicting refund risk, and searching policies) are fast, local, read-only checks. Keeping everything inside one simple loop—read the message, decide what to do, run the tools, and reply—is easier to build, faster to run, and avoids passing data back and forth between multiple bots. It also keeps the entire conversation history and trace in one place.