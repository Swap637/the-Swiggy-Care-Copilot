## Memory module for storing and retrieving conversation history and context chunks.
import re
import numpy as np
from src.rag import get_embedder, cosine_sim

MAX_CONTEXT_TOKENS = 150 ## As per decided in Capstomne project

_NAME_PATTERNS = [
    re.compile(r"\bmy name is\s+([A-Za-z][A-Za-z'-]*)", re.IGNORECASE),
    re.compile(r"\bi am\s+([A-Za-z][A-Za-z'-]*)", re.IGNORECASE),
]
_CITY_PATTERNS = [
    re.compile(r"\bfrom\s+([A-Za-z][A-Za-z\s-]{1,30}?)(?:[.,!?]|$)", re.IGNORECASE),
]
_ORDER_RE = re.compile(r"\bORD\d{6}\b")

def approx_tokens(text: str):
    return len(text.split()) ##Approximate token count as whitespace-separated words.

class Memory: ## """Conversation buffer, key-facts dictionary, and cosine vector memory."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS):
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict] = []
        self.key_facts: dict = {
            "name": None,
            "city": None,
            "last_order_id": None,
        }
        self.vector_memory: list[dict] = []
        self.turn_counter: int = 0
        self.last_dropped_count: int = 0
    
    def add_user_turn(self, text: str) -> None:
        self.turn_counter += 1
        turn_num = self.turn_counter
        self.buffer.append({"role": "user", "text": text})

        # Update key facts
        for pat in _NAME_PATTERNS:
            m = pat.search(text)
            if m:
                self.key_facts["name"] = m.group(1).strip().title()
                break

        for pat in _CITY_PATTERNS:
            m = pat.search(text)
            if m:
                city = m.group(1).strip().rstrip(".,!?")
                # Avoid capturing non-city phrases like "from Pune" -> keep short city
                self.key_facts["city"] = city.title()
                break

        orders = _ORDER_RE.findall(text.upper())
        if orders:
            self.key_facts["last_order_id"] = orders[-1]

        # Embed and store user turn
        vec = get_embedder().encode([text], show_progress_bar=False)[0]
        self.vector_memory.append({"turn": turn_num, "text": text, "vector": vec})
    
    def add_ai_turn(self, text: str):
        self.buffer.append({"role": "AI", "text": text})

    def get_fact(self, key: str, default=None):
        return self.key_facts.get(key, default)

    def recall(self, query: str, k: int = 2):
        if not self.vector_memory:
            return []
        q_vec = get_embedder().encode([query], show_progress_bar=False)[0]
        scored = []
        for entry in self.vector_memory:
            score = cosine_sim(q_vec, entry["vector"])
            scored.append({
                "turn": entry["turn"],
                "text": entry["text"],
                "score": float(score),
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]
    
    def history_for_prompt(self):
        selected = []
        total_tokens = 0
        dropped = False

        for turn in reversed(self.buffer):
            t_tokens = approx_tokens(f"{turn['role']}: {turn['text']}")
            if total_tokens + t_tokens <= self.max_context_tokens or not selected:
                selected.append(turn)
                total_tokens += t_tokens
            else:
                dropped = True
                break

        selected.reverse()
        self.last_dropped_count = len(self.buffer) - len(selected)
        return selected, total_tokens, dropped