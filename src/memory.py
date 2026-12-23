## Memory module for storing and retrieving conversation history and context chunks.
import re
import numpy as np
from sentence_transformers import SentenceTransformer

MAX_CONTEXT_TOKENS = 150  # As decided in the Capstone project

_EMBEDDER = None


def _get_embedder() -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDER


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class Memory:
    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS):
        self.max_context_tokens = max_context_tokens
        # 1. Conversation buffer: list of {"role": "user"|"AI", "text": str}
        self.buffer: list[dict[str, str]] = []
        # 2. Key facts dict (always read via .get())
        self.key_facts: dict[str, str] = {}
        # 3. Vector memory: list of {"turn": int, "text": str, "embedding": np.ndarray}
        self.vector_memory: list[dict] = []
        self._user_turn_count = 0

    def add_turn(self, role: str, text: str):
        """Append a turn to the buffer; if user turn, update key facts & vector memory."""
        self.buffer.append({"role": role, "text": text})
        if role == "user":
            self._user_turn_count += 1
            self._update_key_facts(text)
            emb = _get_embedder().encode(text, convert_to_numpy=True)
            self.vector_memory.append({
                "turn": self._user_turn_count,
                "text": text,
                "embedding": emb,
            })

##  # Name: "I am <Name>" or "My name is <Name>"
    def _update_key_facts(self, text: str):
       
        name_match = re.search(
            r"\b(?:my name is|i am)\s+([A-Z][a-zA-Z]+)\b", text, re.IGNORECASE
        )
        if name_match:
            self.key_facts["name"] = name_match.group(1).strip()

        # City: "from <City>"
        city_match = re.search(r"\bfrom\s+([A-Z][a-zA-Z]+)\b", text, re.IGNORECASE)
        if city_match:
            self.key_facts["city"] = city_match.group(1).strip()

        # Last well-formed order ID
        oid_match = re.search(r"\b(ORD\d{6})\b", text)
        if oid_match:
            self.key_facts["last_order_id"] = oid_match.group(1)

##  """Return the top-k most similar past user turns by cosine similarity."""
    def recall(self, query: str, k: int = 2):
        if not self.vector_memory or not query.strip():
            return []

        q_emb = _get_embedder().encode(query, convert_to_numpy=True)
        scored = []
        for entry in self.vector_memory:
            sim = _cosine_sim(q_emb, entry["embedding"])
            scored.append({
                "turn": entry["turn"],
                "text": entry["text"],
                "score": round(sim, 4),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self):
        selected: list[dict[str, str]] = []
        total_tokens = 0

        for turn in reversed(self.buffer):
            turn_tokens = len(turn["text"].split())
            if total_tokens + turn_tokens > self.max_context_tokens:
                break
            selected.append(turn)
            total_tokens += turn_tokens

        selected.reverse()
        dropped = len(selected) < len(self.buffer)
        return selected, total_tokens, dropped
    
    def add_user_turn(self, text: str) -> None:
        self.add_turn("user", text)

    def add_ai_turn(self, text: str) -> None:
        self.add_turn("AI", text)

    def get_fact(self, key: str, default=None):
        return self.key_facts.get(key, default)