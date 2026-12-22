import os
import re
import math
import joblib
import numpy as np
import pandas as pd
import nltk
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_fscore_support, f1_score, confusion_matrix
from sentence_transformers import SentenceTransformer
from datetime import date
from sklearn.inspection import permutation_importance

# Download required NLTK data once for Lemmatizer
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

_lemmatizer = WordNetLemmatizer()
_stop_words = set(ENGLISH_STOP_WORDS)
_tfidf_bundle = None


# === TASK 1: Text Cleaning & Preprocessing ===
def clean_text(s: str) -> list[str]:
    """
    Cleans text in exact required order:
    1. Lowercase
    2. Remove web addresses, order references (e.g. order #ORD000123), @mentions, #hashtags
    3. Remove punctuation and digits
    4. Tokenise into words
    """
    if not isinstance(s, str):
        return []
    text = s.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\border\s*#?ord\d+\b|#?ord\d+\b", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return text.split()


def preprocess(s: str) -> str:
    """Removes stop words and applies lemmatization on cleaned tokens."""
    tokens = clean_text(s)
    processed = [
        _lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in _stop_words and len(tok) > 1
    ]
    return " ".join(processed)


# === TASK 2: Manual TF-IDF Function ===
def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """Computes TF * IDF where TF = count/total_terms and IDF = log(N/df)."""
    docs_tokens = [doc.split() for doc in corpus]
    target_doc = docs_tokens[doc_index]
    if not target_doc:
        return 0.0
    tf = target_doc.count(term) / len(target_doc)
    df_count = sum(1 for d in docs_tokens if term in d)
    if df_count == 0:
        return 0.0
    idf = math.log(len(docs_tokens) / df_count)
    return tf * idf


# === TASK 6: Ticket Routing Function (Imported by Parts E & F) ===
def classify_ticket(text: str) -> tuple[str, float]:
    """Classifies an incoming ticket and returns (category, confidence)."""
    global _tfidf_bundle
    if _tfidf_bundle is None:
        _tfidf_bundle = joblib.load("models/ticket_tfidf_v1.pkl")
    pipe = _tfidf_bundle["pipeline"]
    classes = _tfidf_bundle["classes"]

    cleaned = preprocess(text)
    probs = pipe.predict_proba([cleaned])[0]
    best_idx = int(probs.argmax())
    return classes[best_idx], float(probs[best_idx])


# === PyTorch MLP Definition (Task 5) ===
class TicketMLP(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=128, num_classes=6, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)  # Raw logits for CrossEntropyLoss


# === Main Training & Reporting Script (Runs only via `python src/text.py`) ===
if __name__ == "__main__":
    df = pd.read_csv("data/raw/tickets.csv")
    TEXT_COL = "ticket_text"
    CAT_COL = "category"

    df["cleaned_tokens"] = df[TEXT_COL].apply(clean_text)
    df["cleaned_text"] = df["cleaned_tokens"].apply(" ".join)
    df["preprocessed"] = df[TEXT_COL].apply(preprocess)

    # TASK 1: Sample 5 tickets
    print("=== TASK 1: 5 Original vs Cleaned ===")
    for i in range(5):
        print(f"{i+1}. ORIG : {df[TEXT_COL].iloc[i]}")
        print(f"   CLEAN: {df['cleaned_text'].iloc[i]}\n")

    # TASK 2: Bag of Words & TF-IDF
    bow_vec = CountVectorizer()
    bow_mat = bow_vec.fit_transform(df["preprocessed"])

    tfidf_vec = TfidfVectorizer()
    tfidf_mat = tfidf_vec.fit_transform(df["preprocessed"])

    def sparsity_pct(mat):
        return (1.0 - (mat.nnz / (mat.shape[0] * mat.shape[1]))) * 100

    print("=== TASK 2: Matrix Stats ===")
    print(f"Vocab Size (BoW)  : {len(bow_vec.vocabulary_)}")
    print(f"BoW Shape         : {bow_mat.shape} | Zero cells: {sparsity_pct(bow_mat):.2f}%")
    print(f"TF-IDF Shape      : {tfidf_mat.shape} | Zero cells: {sparsity_pct(tfidf_mat):.2f}%")

    corpus = df["preprocessed"].tolist()
    doc_idx = next((i for i, d in enumerate(corpus) if "refund" in d.split()), 0)
    term = "refund" if "refund" in corpus[doc_idx].split() else corpus[doc_idx].split()[0]
    score = tfidf_manual(corpus, doc_idx, term)
    print(f"\nManual TF-IDF for doc[{doc_idx}] term='{term}': {score:.6f}")

    unique_terms = set(corpus[doc_idx].split())
    scored = sorted(
        [(t, tfidf_manual(corpus, doc_idx, t)) for t in unique_terms],
        key=lambda x: x[1],
        reverse=True,
    )
    print("Top 5 terms:", [(t, round(s, 4)) for t, s in scored[:5]])

    # TASK 3: Class balance
    print("\n=== TASK 3: Class Balance ===")
    print(df[CAT_COL].value_counts().to_markdown())

    # Shared 80/20 stratified split (random_state=42)
    classes = sorted(df[CAT_COL].unique())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_label = {i: c for c, i in label_to_idx.items()}
    y = df[CAT_COL].map(label_to_idx).values

    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.20, random_state=42, stratify=y
    )

    X_train_prep = df["preprocessed"].iloc[train_idx].tolist()
    X_test_prep = df["preprocessed"].iloc[test_idx].tolist()
    X_train_clean = df["cleaned_text"].iloc[train_idx].tolist()
    X_test_clean = df["cleaned_text"].iloc[test_idx].tolist()
    y_train, y_test = y[train_idx], y[test_idx]

    os.makedirs("models", exist_ok=True)

    def report_metrics(title: str, y_true, y_pred):
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=range(len(classes)), zero_division=0
        )
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        print(f"\n=== {title} ===")
        metrics_df = pd.DataFrame({
            "Category": classes,
            "Precision": np.round(prec, 4),
            "Recall": np.round(rec, 4),
            "F1": np.round(f1, 4),
        })
        print(metrics_df.to_markdown(index=False))
        print(f"\nMacro-F1: {macro_f1:.4f}")

        cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
        cm_df = pd.DataFrame(cm, index=classes, columns=classes)
        print("\n6x6 Confusion Matrix (rows=true, cols=pred):")
        print(cm_df.to_markdown())
        return macro_f1, f1

    # TASK 4: Classifier 1 — TF-IDF + Logistic Regression
    tfidf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    
    tfidf_pipe.fit(X_train_prep, y_train)
    y_pred_tfidf = tfidf_pipe.predict(X_test_prep)

    joblib.dump({"pipeline": tfidf_pipe, "classes": classes}, "models/ticket_tfidf_v1.pkl")
    tfidf_macro, tfidf_f1 = report_metrics("TASK 4: TF-IDF + Logistic Regression", y_test, y_pred_tfidf)

    # TASK 5: Classifier 2 — all-MiniLM-L6-v2 Embeddings + PyTorch MLP
    torch.manual_seed(42)
    np.random.seed(42)

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    X_train_emb = embedder.encode(X_train_clean, show_progress_bar=False)
    X_test_emb = embedder.encode(X_test_clean, show_progress_bar=False)

    assert X_train_emb.shape[1] == 384, f"Expected 384 columns, got {X_train_emb.shape[1]}"
    assert X_test_emb.shape[1] == 384, f"Expected 384 columns, got {X_test_emb.shape[1]}"

    train_ds = TensorDataset(
        torch.tensor(X_train_emb, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    mlp = TicketMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)

    EPOCHS = 120
    print("\n=== TASK 5: PyTorch MLP Training Loss (every 10 epochs) ===")
    print("| Epoch | Train Loss |")
    print("|---:|---:|")

    for epoch in range(1, EPOCHS + 1):
        mlp.train()
        running_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()          # 1. Clear gradients
            logits = mlp(bx)               # 2. Forward pass
            loss = criterion(logits, by)   # 3. Compute loss
            loss.backward()                # 4. Backward pass
            optimizer.step()               # 5. Parameter update
            running_loss += loss.item() * len(bx)
        if epoch % 10 == 0:
            print(f"| {epoch} | {running_loss / len(train_ds):.4f} |")

    mlp.eval()
    with torch.no_grad():
        test_logits = mlp(torch.tensor(X_test_emb, dtype=torch.float32))
        y_pred_mlp = torch.argmax(test_logits, dim=1).numpy()

    torch.save(mlp.state_dict(), "models/ticket_mlp_v1.pt")
    mlp_macro, mlp_f1 = report_metrics("TASK 5: MiniLM + PyTorch MLP", y_test, y_pred_mlp)

    # TASK 6: Comparison Table, Misclassified Tickets & Routing Sanity Check
    print("\n=== TASK 6: Classifier Comparison (F1) ===")
    comp_df = pd.DataFrame({
        "Category": classes + ["MACRO-F1"],
        "TF-IDF + LogReg": list(np.round(tfidf_f1, 4)) + [round(tfidf_macro, 4)],
        "MiniLM + MLP": list(np.round(mlp_f1, 4)) + [round(mlp_macro, 4)],
    })
    print(comp_df.to_markdown(index=False))

    print("\n=== TASK 6: Sample Misclassified Test Tickets ===")
    shown = 0
    for label, preds in [("TF-IDF + LogReg", y_pred_tfidf), ("MiniLM + MLP", y_pred_mlp)]:
        wrong_pos = np.where(preds != y_test)[0]
        for p in wrong_pos:
            if shown >= 5:
                break
            raw_i = test_idx[p]
            print(
                f"- [{label}] Ticket: \"{df[TEXT_COL].iloc[raw_i]}\" | "
                f"True: `{idx_to_label[y_test[p]]}` | Pred: `{idx_to_label[preds[p]]}`"
            )
            shown += 1

    sample_cat, sample_conf = classify_ticket("my order has not arrived and it is late")
    print(f"\nclassify_ticket sanity check -> ({sample_cat}, {sample_conf:.4f})")
    
   