import re
from src.rag import retrieve, EVAL_QUESTIONS

SYSTEM_PROMPT_PATH = "prompts/system_prompt.md"
# Initial threshold — verify/adjust after inspecting the 15 top-1 scores from Task 6
MIN_SCORE = 0.30

OUT_OF_SCOPE_QUESTIONS = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def _load_system_prompt() -> str:
    with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_prompt(query: str, chunks: list[dict], history: list[dict] | None = None):
    if not chunks:
        context_block = "INSUFFICIENT"
    else:
        lines = []
        for c in chunks:
            tag = c.get("id", "POLICY")
            text = c.get("text", "").replace("\n", " ").strip()
            lines.append(f"[{tag}] {text}")
        context_block = "\n".join(lines)

    hist_block = ""
    if history:
        hist_lines = [f"{h['role']}: {h['text']}" for h in history]
        hist_block = "\nConversation History:\n" + "\n".join(hist_lines) + "\n"

    static_prompt = _load_system_prompt()
    return (
        f"{static_prompt}\n"
        f"{hist_block}\n"
        f"Active Question:\n{query}\n\n"
        f"Active Context:\n{context_block}\n\n"
        f"Answer:"
    )

def mock_llm(prompt: str) -> str:
    """Deterministic local mock LLM that reads ONLY the first Active Context chunk."""
    matches = list(re.finditer(r"Active Context:\s*\n(.*?)\n\s*Answer:", prompt, flags=re.DOTALL))
    if not matches:
        return "No policy found for this question."

    ctx = matches[-1].group(1).strip()
    if not ctx or ctx.upper().startswith("INSUFFICIENT"):
        return "No policy found for this question."

    first_line = ctx.splitlines()[0].strip()
    tag_match = re.match(r"^\[([^\]]+)\]\s*(.*)$", first_line)
    if not tag_match:
        return "No policy found for this question."

    tag, body = tag_match.group(1).strip(), tag_match.group(2).strip()
    words = body.split()
    if len(words) > 65:
        body = " ".join(words[:65]).rstrip(".,;") + "."
    return f"{body} [{tag}]"


def answer(query: str, k: int = 3, min_score: float = MIN_SCORE) -> dict:
    """Retrieves top chunks, applies MIN_SCORE threshold, builds prompt, calls mock_llm."""
    hits = retrieve(query, k=k)
    top_score = hits[0]["score"] if hits else 0.0
    if not hits or top_score < min_score:
        prompt = build_prompt(query, [])
        return {
            "answer": mock_llm(prompt),
            "top_id": hits[0]["id"] if hits else None,
            "top_score": top_score,
            "refused": True,
        }
    prompt = build_prompt(query, hits)
    return {
        "answer": mock_llm(prompt),
        "top_id": hits[0]["id"],
        "top_score": top_score,
        "refused": False,
    }


if __name__ == "__main__":
    print(f"=== TASK 6: Hallucination Check (MIN_SCORE={MIN_SCORE}) ===")
    print("| # | Scope | Query | Top-1 ID | Top-1 Score | Refused? | Answer |")
    print("|---:|---|---|---|---:|---|---|")

    in_correct = 0
    in_refused = 0
    for qnum, qtext, gold in EVAL_QUESTIONS:
        res = answer(qtext)
        if res["refused"]:
            in_refused += 1
        elif res["top_id"] == gold:
            in_correct += 1
        short_ans = res["answer"].replace("|", "/")
        print(f"| {qnum} | In-Scope | {qtext} | {res['top_id']} | {res['top_score']:.4f} | {res['refused']} | {short_ans} |")

    oos_refused = 0
    for idx, qtext in enumerate(OUT_OF_SCOPE_QUESTIONS, start=13):
        res = answer(qtext)
        if res["answer"] == "No policy found for this question.":
            oos_refused += 1
        print(f"| {idx} | Out-of-Scope | {qtext} | {res['top_id']} | {res['top_score']:.4f} | {res['refused']} | {res['answer']} |")

    print(f"\nIn-scope correct policy ID: {in_correct}/12 | In-scope wrongly refused: {in_refused}/12")
    print(f"Out-of-scope correctly refused: {oos_refused}/3")