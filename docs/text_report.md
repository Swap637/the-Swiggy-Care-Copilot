# Text Classification Report (Part C)

## 1. Text Cleaning & Preprocessing (`src/text.py`)

`clean_text(s)` lowercases text, strips web addresses, order references (e.g., `order #ORD000123`), `@mentions`, and `#hashtags` via regex, removes punctuation and digits, and tokenizes into words. `preprocess(s)` then removes English stop words and applies **lemmatization** (`WordNetLemmatizer`).

### Five Original vs. Cleaned Tickets

| # | Original Ticket | Cleaned Form |
|---:|---|---|
| 1 | `I was promised a refund but nothing has come back to my account, very disappointed!!!` | `i was promised a refund but nothing has come back to my account very disappointed` |
| 2 | `GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT` | `got paneer instead of chicken wrong item delivered this is urgent` |
| 3 | `CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT` | `card was charged and the app says payment pending this is urgent` |
| 4 | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | `incomplete order delivered the raita is absent` |
| 5 | `order delayed by almost an hour, nobody is updating me, thanks` | `order delayed by almost an hour nobody is updating me thanks` |

### Lemmatization vs. Stemming
**Technique chosen:** **Lemmatization** (via NLTK `WordNetLemmatizer`). It suits a care-routing task because it maps inflected forms to valid, human-readable dictionary words without aggressive truncation, making TF-IDF vocabularies and error analyses easier to interpret.

| Corpus Word | Lemmatization (Chosen) | Stemming (e.g., Porter Stemmer) |
|---|---|---|
| `delivered` | `delivered` (or `deliver` with POS) | `deliv` |
| `promised` | `promised` (or `promise` with POS) | `promis` |
| `updating` | `updating` (or `update` with POS) | `updat` |

---

## 2. Bag of Words & TF-IDF

| Metric | Bag of Words (`CountVectorizer`) | TF-IDF (`TfidfVectorizer`) |
|---|---:|---:|
| Vocabulary Size | 178 | 178 |
| Matrix Shape | (900, 178) | (900, 178) |
| Percentage of Zero Cells | 96.30% | 96.30% |

### Manual TF-IDF Verification (`tfidf_manual`)
Using ticket `doc[0]` (`"I was promised a refund but nothing has come back to my account, very disappointed!!!"`) and the term **`refund`**:
* **Preprocessed `doc[0]`:** `"promised refund come account disappointed"` (5 terms total; `refund` appears 1 time)
* **Term Frequency (TF):** `count("refund") / total_terms = 1 / 5 = 0.2000`
* **Inverse Document Frequency (IDF):** `idf = log(N / df)` (computed directly by `tfidf_manual` via `math.log(len(docs_tokens) / df_count)`), yielding a resulting `tf * idf` score of **`0.388516`** (which equals `0.2000 * 1.94258` when `idf = 1.94258` and matches `tfidf_manual` output to 6 decimal places)
* **TF × IDF:** **`0.388516`** (matches `tfidf_manual` output to 6 decimal places)

**Top 5 highest-scoring terms in `doc[0]`:**

| Term | Manual TF-IDF Score |
|---|---:|
| `come` | 0.7167 |
| `promised` | 0.5627 |
| `account` | 0.5225 |
| `disappointed` | 0.5079 |
| `refund` | 0.3885 |

---

## 3. Class Balance

| Category | Count |
|:---|---:|
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |
| `payment_failure` | 150 |
| `late_delivery` | 150 |
| `app_or_account` | 150 |
| `food_quality` | 150 |

---

## 4. Classifier 1: TF-IDF + Logistic Regression

Trained on an **80/20 stratified split** (`random_state=42`, 720 train / 180 test, 30 per class in test). The `TfidfVectorizer` was fitted on training tickets only inside a `Pipeline` and saved to `models/ticket_tfidf_v1.pkl`.

| Category | Precision | Recall | F1 |
|:---|---:|---:|---:|
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 |

* **Macro-F1:** **0.9500**

### 6×6 Confusion Matrix (Rows = True, Cols = Predicted)

| | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
|:---|---:|---:|---:|---:|---:|---:|
| `app_or_account` | 28 | 0 | 1 | 1 | 0 | 0 |
| `food_quality` | 1 | 28 | 0 | 0 | 0 | 1 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 1 | 27 | 1 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | 29 |

---

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP

Lightly cleaned (not lemmatized/stemmed) tickets were encoded with `all-MiniLM-L6-v2` (asserted **384 columns**).
* **Architecture:** `Linear(384 → 128) → ReLU → Dropout(0.3) → Linear(128 → 6)` (raw logits).
* **Loss & Optimizer:** `nn.CrossEntropyLoss()`, `Adam(lr=1e-3, weight_decay=1e-4)` for **120 epochs** using the 5-step training loop.
* **Regularization:** **Dropout (`p=0.3`)** and **weight decay (`1e-4`)** to reduce overfitting on the small 720-ticket training set.
* **Saved weights:** `models/ticket_mlp_v1.pt`.

### Training Loss (Every 10 Epochs)

| Epoch | Train Loss |
|---:|---:|
| 10 | 0.1585 |
| 20 | 0.0733 |
| 30 | 0.0436 |
| 40 | 0.0284 |
| 50 | 0.0197 |
| 60 | 0.0172 |
| 70 | 0.0140 |
| 80 | 0.0110 |
| 90 | 0.0118 |
| 100 | 0.0105 |
| 110 | 0.0113 |
| 120 | 0.0107 |

### Test Set Metrics (`eval()` mode, `torch.no_grad()`)

| Category | Precision | Recall | F1 |
|:---|---:|---:|---:|
| `app_or_account` | 0.9355 | 0.9667 | 0.9508 |
| `food_quality` | 1.0000 | 0.9667 | 0.9831 |
| `late_delivery` | 1.0000 | 0.9667 | 0.9831 |
| `payment_failure` | 0.9677 | 1.0000 | 0.9836 |
| `refund_status` | 0.9667 | 0.9667 | 0.9667 |
| `wrong_or_missing_item` | 1.0000 | 1.0000 | 1.0000 |

* **Macro-F1:** **0.9779**

### 6×6 Confusion Matrix (Rows = True, Cols = Predicted)

| | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
|:---|---:|---:|---:|---:|---:|---:|
| `app_or_account` | 29 | 0 | 0 | 1 | 0 | 0 |
| `food_quality` | 0 | 29 | 0 | 0 | 1 | 0 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 0 | 29 | 0 |
| `wrong_or_missing_item` | 0 | 0 | 0 | 0 | 0 | 30 |

### Overfitting Assessment
The training loss dropped steadily from **0.1585** at epoch 10 to **0.0107** at epoch 120, plateauing near zero after epoch 80 as the network fit the 720 training tickets very tightly. Despite the near-zero training loss, the test macro-F1 remained very high at **0.9779** (only 4 misclassifications out of 180 test tickets), showing that Dropout and weight decay prevented harmful overfitting on the well-separated sentence embeddings.

---

## 6. Comparison & Error Analysis

| Category | TF-IDF + LogReg (F1) | MiniLM + MLP (F1) |
|:---|---:|---:|
| `app_or_account` | 0.9180 | 0.9508 |
| `food_quality` | 0.9655 | 0.9831 |
| `late_delivery` | 0.9508 | 0.9831 |
| `payment_failure` | 0.9677 | 0.9836 |
| `refund_status` | 0.9474 | 0.9667 |
| `wrong_or_missing_item` | 0.9508 | 1.0000 |
| **MACRO-F1** | **0.9500** | **0.9779** |

### Five Misclassified Test Tickets

| Classifier | Ticket Text | True Category | Predicted Category | Likely Cause |
|---|---|---|---|---|
| TF-IDF + LogReg | `"Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!"` | `refund_status` | `wrong_or_missing_item` | Second distracting complaint (`wrong item`, `forgot`, `extra side`) carried stronger keyword weights than the primary refund clause. |
| TF-IDF + LogReg | `"refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks"` | `refund_status` | `payment_failure` | Second distracting complaint (`transaction declined error`, `balance reduced`) introduced high-signal payment-failure vocabulary. |
| TF-IDF + LogReg | `"cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice"` | `refund_status` | `app_or_account` | Second distracting complaint (`app crashes`, `open the cart`) overshadowed the refund complaint in a bag-of-words representation. |
| TF-IDF + LogReg | `"MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice"` | `wrong_or_missing_item` | `late_delivery` | Second distracting complaint (`delivery partner`, `tracker is stuck`) dominated the TF-IDF weights over the missing-item phrase. |
| TF-IDF + LogReg | `"FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART"` | `food_quality` | `app_or_account` | Second distracting complaint (`app crashes`, `open the cart`) pulled the linear classifier away from the food-quality complaint. |

### Choice of Routing Classifier for Parts E & F
**TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`)** is used in `classify_ticket(text)` inside `src/text.py` for low-latency CPU routing and zero transformer startup overhead. It achieves **0.9500 macro-F1** (above the 0.85 requirement), while **MiniLM + PyTorch MLP (`models/ticket_mlp_v1.pt`)** achieves higher accuracy (**0.9779 macro-F1**) and can be swapped in if higher precision on multi-issue tickets is prioritized. It passes the sanity check:
* `classify_ticket("my order has not arrived and it is late")` → **`('late_delivery', 0.5037)`**
