## Created by swap Agent models (Fixed for Part E)
import re
from src.text import classify_ticket
from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.tools import (
    ORDER_ID_RE,
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy,
)

_ANY_ORD_TOKEN_RE = re.compile(r"\bORD[A-Za-z0-9]+\b")
_POLICY_WORDS_RE = re.compile(
    r"\b(policy|rule|eligible|allowed|free|refund|timeline|upi|card|promo|coupon|code|sim|gold|delivery fee|freeze|freezes|crash|cancel|cancellation|cash|cod|escalat|who do i talk|how long)\b",
    re.IGNORECASE,
)
_LATENESS_RE = re.compile(
    r"\b(late|delayed|delay|compensation|compensat|wait|waiting|arrived|reached|tracker|eta)\b",
    re.IGNORECASE,
)
_MEMORY_RE = re.compile(
    r"\b(remind me|what is my name|my name|which order|what did i ask|earlier|remember)\b",
    re.IGNORECASE,
)


def run_agent(message: str, session: Memory) -> dict:
    """Execute Perceive -> Reason -> Act -> Observe and return answer + trace."""
    trace: list[dict] = []
    raw_text = message if isinstance(message, str) else ""
    stripped = raw_text.strip()

    # 1. PERCEIVE
    found_tokens = [m.group(0).upper() for m in _ANY_ORD_TOKEN_RE.finditer(stripped)]
    order_id = found_tokens[0] if found_tokens else None
    category, confidence = (classify_ticket(stripped) if stripped else ("unknown", 0.0))
    perceived = {
        "raw_text": raw_text,
        "order_id": order_id,
        "category": category,
        "confidence": round(confidence, 4),
    }

    # Empty / whitespace-only guard
    if not stripped:
        thought = "Message is empty or whitespace-only; refusing without calling any tool."
        answer_text = "Please provide a message so I can help with your order or care policy question."
        trace.append({
            "thought": thought,
            "action": "none",
            "action_input": perceived,
            "observation": {"refused": True, "reason": "empty_message"},
        })
        return {"answer": answer_text, "trace": trace, "tools_called": []}

    # Malformed order ID guard
    if order_id is not None and not ORDER_ID_RE.match(order_id):
        thought = f"Order ID '{order_id}' is malformed (must match ORD + 6 digits); refusing without calling tools."
        answer_text = (
            f"The order ID '{order_id}' is not valid. Please share a valid order ID "
            "in the format ORD followed by 6 digits (for example, ORD000266)."
        )
        trace.append({
            "thought": thought,
            "action": "none",
            "action_input": {"order_id": order_id},
            "observation": {"refused": True, "reason": "malformed_order_id"},
        })
        session.add_user_turn(raw_text)
        session.add_ai_turn(answer_text)
        return {"answer": answer_text, "trace": trace, "tools_called": []}

    # FIX 1: Recall past turns BEFORE adding the current user turn so Turn 12 doesn't self-match (sim=1.0)
    recalled = session.recall(stripped, k=2)

    # Record user turn & read memory context
    session.add_user_turn(raw_text)
    remembered_order = session.get_fact("last_order_id")
    is_memory_q = bool(_MEMORY_RE.search(stripped))
    is_lateness_q = bool(_LATENESS_RE.search(stripped)) or category == "late_delivery"
    is_policy_q = bool(_POLICY_WORDS_RE.search(stripped)) or (
        order_id is None
        and confidence >= 0.6
        and category in {
            "refund_status",
            "wrong_or_missing_item",
            "food_quality",
            "app_or_account",
        }
    )

    # 2. REASON (explicit rule table)
    effective_order_id = order_id or (remembered_order if is_lateness_q else None)
    actions: list[tuple[str, object]] = []

    if effective_order_id:
        actions.append(("get_order_details", effective_order_id))
        # FIX 2: Always run check_delay_compensation for any valid effective order ID
        actions.append(("check_delay_compensation", effective_order_id))
        if is_lateness_q or category in {
            "refund_status",
            "wrong_or_missing_item",
            "food_quality",
        }:
            actions.append(("predict_refund_risk", effective_order_id))

    if is_policy_q and not is_memory_q:
        actions.append(("search_policy", stripped))

    thought = (
        f"Category={category} ({confidence:.2f}); order_id={order_id or 'none'}; "
        f"remembered_order={remembered_order or 'none'}; "
        f"planned_tools={[a[0] for a in actions] or ['memory_or_direct']}."
    )

    # 3. ACT
    observations: dict[str, object] = {}
    tools_called: list[str] = []

    for tool_name, tool_input in actions:
        if tool_name == "get_order_details":
            obs = get_order_details(tool_input)
        elif tool_name == "check_delay_compensation":
            obs = check_delay_compensation(tool_input)
        elif tool_name == "predict_refund_risk":
            obs = predict_refund_risk(tool_input)
        elif tool_name == "search_policy":
            obs = search_policy(tool_input)
        else:
            obs = {"error": f"Unknown tool {tool_name}"}

        observations[tool_name] = obs
        tools_called.append(tool_name)
        trace.append({
            "thought": thought,
            "action": tool_name,
            "action_input": tool_input,
            "observation": obs,
        })

        # Validation rule: if well-formed order ID is not found, stop before other tools
        if tool_name == "get_order_details" and isinstance(obs, dict) and "error" in obs:
            answer_text = (
                f"I could not find order {tool_input} in our records, so I cannot check "
                "compensation or refund risk. Please double-check the order ID."
            )
            session.add_ai_turn(answer_text)
            return {"answer": answer_text, "trace": trace, "tools_called": tools_called}

    # 4. OBSERVE & ANSWER
    buffer_view, buf_tokens, dropped_older = session.history_for_prompt()
    facts = session.key_facts

    context_chunks: list[dict] = []
    if is_memory_q:
        facts_str = (
            f"Customer name: {facts.get('name') or 'unknown'}; "
            f"city: {facts.get('city') or 'unknown'}; "
            f"last_order_id: {facts.get('last_order_id') or 'none'}."
        )
        recalled_str = " | ".join(
            f"Turn {r['turn']} (sim={r['score']:.3f}): {r['text']}" for r in recalled
        )
        context_chunks.append({
            "id": "MEMORY",
            "text": f"{facts_str} Recalled turns -> {recalled_str}".strip(),
        })

    if "check_delay_compensation" in observations and isinstance(observations["check_delay_compensation"], dict):
        comp = observations["check_delay_compensation"]
        if "compensation_inr" in comp:
            context_chunks.append({
                "id": "P01",
                "text": (
                    f"Order {comp['order_id']} has delay_min={comp['delay_min']}, "
                    f"compensation_inr={comp['compensation_inr']} under policy P01."
                ),
            })

    if "search_policy" in observations and isinstance(observations["search_policy"], list):
        for hit in observations["search_policy"]:
            context_chunks.append({"id": hit["id"], "text": hit["text"]})

    if not context_chunks:
        facts_str = (
            f"Customer name: {facts.get('name') or 'unknown'}; "
            f"last_order_id: {facts.get('last_order_id') or 'none'}."
        )
        context_chunks.append({"id": "MEMORY", "text": facts_str})

    prompt = build_prompt(stripped, context_chunks, history=buffer_view)
    answer_text = mock_llm(prompt)

    if is_memory_q:
        name = facts.get("name") or "unknown"
        last_ord = facts.get("last_order_id") or "none"
        top_rec = recalled[0] if recalled else None
        rec_note = (
            f" (recalled turn {top_rec['turn']}, similarity {top_rec['score']:.3f})"
            if top_rec
            else ""
        )
        answer_text = (
            f"Customer name: {name}; remembered order: {last_ord}{rec_note}. "
            f"Earlier question context: {top_rec['text'] if top_rec else ''} [MEMORY]"
        )

    session.add_ai_turn(answer_text)
    return {
        "answer": answer_text,
        "trace": trace,
        "tools_called": tools_called,
        "memory_meta": {
            "buffer_tokens": buf_tokens,
            "dropped_older": dropped_older,
            "key_facts": dict(facts),
            "recalled": recalled,
        },
    }