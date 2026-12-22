## RAG BY Swapnil Kanire
import os
import re
import json
import math
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

POLICY_PATH = "data/raw/policies.md"
STORE_JSON_PATH = "data/processed/policy_store.json"
STORE_VEC_PATH = "data/processed/policy_vectors.npy"

_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2") # As trained and Learn From Aditya Jain
    return _embedder

# === Task 1 Creating the Chunks of the Policies ,
# Splits policies.md into one chunk per policy section (P01 to P12).

def chunk_by_section(text: str):
    parts = re.split(r"(?=^##\s+P\d+)", text, flags=re.MULTILINE)
    chunks = []
    for part in parts:
        part = part.strip()
        m = re.match(r"^##\s+(P\d+)\b", part)
        if m:
            chunks.append({"id": m.group(1), "text": part})
    return chunks

# Cuts the whole handbook text into fixed 200-character chunks.
# For Model Wuindow
def chunk_fixed_size(text: str, size: int = 200) -> list[dict]:
    chunks = []
    for i in range(0, len(text), size):
        chunks.append({"id": f"F{i // size:02d}", "text": text[i : i + size]})
    return chunks

# === TASK 2: Manual Cosine Similarity ===
# checking the Cosine Similarity between two vectors
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Computes cosine similarity using dot product and vector magnitudes."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


# === TASK 3: Persist & Retrieve ===
def build_and_save_store(policy_path: str = POLICY_PATH) -> list[dict]:
    with open(policy_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    sec_chunks = chunk_by_section(raw_text)
    embedder = get_embedder()
    vecs = embedder.encode([c["text"] for c in sec_chunks], show_progress_bar=False)
    assert vecs.shape[1] == 384, f"Expected 384 dims, got {vecs.shape[1]}"

    os.makedirs("data/processed", exist_ok=True)
    np.save(STORE_VEC_PATH, vecs)
    meta = [{"id": c["id"], "text": c["text"], "vec_idx": i} for i, c in enumerate(sec_chunks)]
    with open(STORE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return [{"id": c["id"], "text": c["text"], "vector": vecs[i]} for i, c in enumerate(sec_chunks)]


def load_store() -> list[dict]:
    if not (os.path.exists(STORE_JSON_PATH) and os.path.exists(STORE_VEC_PATH)):
        return build_and_save_store()
    with open(STORE_JSON_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    vecs = np.load(STORE_VEC_PATH)
    return [{"id": m["id"], "text": m["text"], "vector": vecs[m["vec_idx"]]} for m in meta]


def retrieve(query: str, k: int = 3, store: list[dict] | None = None) -> list[dict]:
    """Embeds query, scores every chunk by cosine_sim, returns top k descending."""
    if store is None:
        store = load_store()
    q_vec = get_embedder().encode([query], show_progress_bar=False)[0]
    scored = []
    for entry in store:
        score = cosine_sim(q_vec, entry["vector"])
        scored.append({"id": entry["id"], "text": entry["text"], "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


# === TASK 4: Keyword Baseline ===
def _tokenize_kw(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return {w for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 1}


def retrieve_keyword(query: str, k: int = 3, chunks: list[dict] | None = None) -> list[dict]:
    if chunks is None:
        chunks = load_store()
    q_words = _tokenize_kw(query)
    scored = []
    for c in chunks:
        c_words = _tokenize_kw(c["text"])
        overlap = len(q_words & c_words)
        scored.append({"id": c["id"], "text": c["text"], "score": float(overlap)})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]

# Labelled evaluation set
EVAL_QUESTIONS = [
    (1, "My food reached after an hour, do I get anything for the wait?", "P01"),
    (2, "How long until the money is back in my bank account after cancelling?", "P02"),
    (3, "They forgot to include my raita", "P03"),
    (4, "The biryani was stone cold and soggy when it arrived", "P04"),
    (5, "Amount debited from my UPI but the order did not go through", "P05"),
    (6, "Can I pay by cash for a 3000 rupee order?", "P06"),
    (7, "I changed my mind right after placing the order, any charge?", "P07"),
    (8, "Can I use two coupons together?", "P08"),
    (9, "I got a new SIM and need to update my registered number", "P09"),
    (10, "The app freezes whenever I open the cart", "P10"),
    (11, "Do Gold members pay delivery fee on small orders?", "P11"),
    (12, "Nobody solved my issue for three days, who do I talk to?", "P12"),
]


if __name__ == "__main__":
    with open(POLICY_PATH, "r", encoding="utf-8") as f:
        raw_text = f.read()
        
    # TASK 1: Chunking 
    sec_chunks = chunk_by_section(raw_text)
    fix_chunks = chunk_fixed_size(raw_text, size=200)
    print("=== TASK 1: Chunking ===")
    print(f"Section chunker count   : {len(sec_chunks)}")
    print(f"Fixed-size chunker count: {len(fix_chunks)} (size=200 chars)")
    print("\nThree sample mid-word/mid-sentence fixed-size chunks:")
    for idx in [1, 3, 5]:
        if idx < len(fix_chunks):
            print(f"--- Chunk {fix_chunks[idx]['id']} ---")
            print(repr(fix_chunks[idx]["text"]))

    # TASK 2: Embeddings & Cosine Similarity Check
    embedder = get_embedder()
    sec_vecs = embedder.encode([c["text"] for c in sec_chunks], show_progress_bar=False)
    fix_vecs = embedder.encode([c["text"] for c in fix_chunks], show_progress_bar=False)
    assert sec_vecs.shape[1] == 384 and fix_vecs.shape[1] == 384

    print("\n=== TASK 2: Cosine Similarity Verification ===")
    max_diff = 0.0
    pairs_checked = 0
    for i in range(5):
        for j in range(5):
            if i != j:
                ours = cosine_sim(sec_vecs[i], sec_vecs[j])
                sk = float(cosine_similarity([sec_vecs[i]], [sec_vecs[j]])[0, 0])
                diff = abs(ours - sk)
                max_diff = max(max_diff, diff)
                pairs_checked += 1
    assert max_diff < 1e-6, f"Cosine diff too large: {max_diff}"
    print(f"Checked {pairs_checked} vector pairs | Max absolute difference: {max_diff:.2e}")

    # TASK 3: Persist section store
    sec_store = build_and_save_store(POLICY_PATH)
    fix_store = [{"id": c["id"], "text": c["text"], "vector": fix_vecs[i]} for i, c in enumerate(fix_chunks)]
    print(f"\n=== TASK 3: Persisted store to {STORE_JSON_PATH} and {STORE_VEC_PATH} ===")

    # Helper: check if fixed-size chunk overlaps the true policy section text
    sec_body = {c["id"]: c["text"] for c in sec_chunks}
    def fixed_matches(chunk_text: str, target_id: str) -> bool:
        target = sec_body[target_id]
        # Check if any 25-char snippet of the chunk appears in the target section
        for start in range(0, max(1, len(chunk_text) - 24), 10):
            if chunk_text[start : start + 25].strip() in target:
                return True
        return False

    # TASK 4: Evaluate Retrieval
    print("\n=== TASK 4: Retrieval Evaluation (12 In-Scope Questions) ===")
    sec_h1 = sec_h3 = 0
    fix_h1 = fix_h3 = 0
    kw_h1 = kw_h3 = 0
    rows = []

    for qnum, qtext, gold in EVAL_QUESTIONS:
        s_res = retrieve(qtext, k=3, store=sec_store)
        f_res = retrieve(qtext, k=3, store=fix_store)
        k_res = retrieve_keyword(qtext, k=3, chunks=sec_chunks)

        if s_res[0]["id"] == gold: sec_h1 += 1
        if any(r["id"] == gold for r in s_res): sec_h3 += 1

        if fixed_matches(f_res[0]["text"], gold): fix_h1 += 1
        if any(fixed_matches(r["text"], gold) for r in f_res): fix_h3 += 1

        if k_res[0]["id"] == gold: kw_h1 += 1
        if any(r["id"] == gold for r in k_res): kw_h3 += 1

        rows.append({
            "#": qnum,
            "Question": qtext,
            "Gold": gold,
            "Section Top-1": f"{s_res[0]['id']} ({s_res[0]['score']:.3f})",
            "Fixed Top-1": f"{f_res[0]['id']} ({'OK' if fixed_matches(f_res[0]['text'], gold) else 'MISS'})",
            "Keyword Top-1": f"{k_res[0]['id']} ({int(k_res[0]['score'])})",
        })

    print(pd.DataFrame(rows).to_markdown(index=False))
    print("\n### Hit@1 and Hit@3 Summary")
    summary_df = pd.DataFrame([
        {"Method": "Section Chunker (MiniLM)", "Hit@1": f"{sec_h1}/12 ({sec_h1/12*100:.1f}%)", "Hit@3": f"{sec_h3}/12 ({sec_h3/12*100:.1f}%)"},
        {"Method": "Fixed-Size Chunker (MiniLM)", "Hit@1": f"{fix_h1}/12 ({fix_h1/12*100:.1f}%)", "Hit@3": f"{fix_h3}/12 ({fix_h3/12*100:.1f}%)"},
        {"Method": "Keyword Baseline", "Hit@1": f"{kw_h1}/12 ({kw_h1/12*100:.1f}%)", "Hit@3": f"{kw_h3}/12 ({kw_h3/12*100:.1f}%)"},
    ])
    print(summary_df.to_markdown(index=False))