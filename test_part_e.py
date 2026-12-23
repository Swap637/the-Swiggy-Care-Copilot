from src.memory import Memory
from src.agent import run_agent

print("=== 1. VALIDATION CASES ===")
for label, msg in [("Empty", "   "), ("Malformed", "Where is ORD00026?"), ("Missing", "ORD999999 never reached me")]:
    s = Memory()
    r = run_agent(msg, s)
    print(f"[{label}] tools={r['tools_called']} | answer={r['answer']}")

print("\n=== 2. 12-TURN SCRIPTED SESSION ===")
session = Memory()
turns = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
for i, msg in enumerate(turns, 1):
    r = run_agent(msg, session)
    m = r.get("memory_meta", {})
    print(f"\nTurn {i}: {msg}\n  Answer : {r['answer']}\n  Tools  : {r['tools_called']}\n  Tokens : {m.get('buffer_tokens',0)}/150 | Dropped: {m.get('dropped_older',False)} | Recalled: {[(x['turn'], x['score']) for x in m.get('recalled', [])]}")

print("\n=== 3. 8 SCENARIOS ===")
for num, msg in [
    (1, "ORD000266 was delivered so late, what do I get?"),
    (2, "Order ORD000047 arrived late"),
    (3, "ORD000009 reached after a long wait"),
    (4, "ORD000001 was a bit late"),
    (5, "ORD000002 was fine, just checking the status"),
    (6, "ORD999999 never reached me"),
    (7, "Where is ORD00026?"),
    (8, "How long does a card refund take?"),
]:
    r = run_agent(msg, Memory())
    print(f"Scenario {num}: tools={r['tools_called']} | answer={r['answer']}")
