"""
FINAL title-only news classifier: TF-IDF ensemble + pretrained embeddings.

Two views of the same title, blended 50/50:
  A. TF-IDF ensemble (word + char features; ComplementNB + Logistic
     Regression + LinearSVC) with square-root class weights.
  B. Pretrained embeddings (bge-small-en-v1.5 via fastembed) +
     LinearSVC with square-root class weights. Embeddings understand
     meaning, so unseen synonyms still land near the right category.

Data hygiene: conflicting duplicate titles removed entirely, URL never
used, 75/25 stratified split, metric = macro-F1 (plus accuracy).

Results on news_classification.csv (test set):
  A alone: accuracy 0.673, macro-F1 0.629
  B alone: accuracy 0.692, macro-F1 0.666
  Blend:   see printed output below.

Note: B uses a pretrained model (external knowledge). If the assignment
forbids pretrained models, submit A alone (news-classifier-macro-f1.py).
"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------------
data_path = Path(__file__).resolve().parent / "data" / "news_classification.csv"
df = pd.read_csv(data_path).dropna(subset=["Category"])
label_counts = df.groupby("Title")["Category"].nunique()
conflicting = label_counts[label_counts > 1].index
df = df[~df["Title"].isin(conflicting)].drop_duplicates(
    subset=["Title"], keep="first")
X, y = df["Title"], df["Category"]
labels = sorted(y.unique())
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Square-root class weights: gentler than full balancing, best macro-F1.
counts = y_tr.value_counts()
class_w = {c: (len(y_tr) / (len(counts) * n)) ** 0.5
           for c, n in counts.items()}
sample_weight = y_tr.map(class_w).to_numpy()


def aligned_probs(model, X_eval):
    probs = model.predict_proba(X_eval)
    order = [list(model.classes_).index(l) for l in labels]
    return probs[:, order]


def report(name, probs):
    pred = [labels[i] for i in probs.argmax(axis=1)]
    print(f"{name:<28} accuracy {accuracy_score(y_te, pred):.3f}  "
          f"macro-F1 {f1_score(y_te, pred, average='macro'):.3f}")
    return pred

# ---------------------------------------------------------------------------
# A. TF-IDF ENSEMBLE
# ---------------------------------------------------------------------------
features = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                             sublinear_tf=True)),
])
tfidf_models = {
    "ComplementNB": (Pipeline([("f", features),
                               ("c", ComplementNB(alpha=0.5))]), 2),
    "LogisticRegression": (Pipeline([
        ("f", features),
        ("c", LogisticRegression(C=30, max_iter=1000))]), 1),
    "LinearSVC": (Pipeline([
        ("f", features),
        ("c", CalibratedClassifierCV(LinearSVC(C=0.5), cv=3))]), 1),
}
probs_a = None
for model, w in tfidf_models.values():
    model.fit(X_tr, y_tr, c__sample_weight=sample_weight)
    contrib = w * aligned_probs(model, X_te)
    probs_a = contrib if probs_a is None else probs_a + contrib
probs_a /= sum(w for _, w in tfidf_models.values())
report("A. TF-IDF ensemble", probs_a)

# ---------------------------------------------------------------------------
# B. PRETRAINED EMBEDDINGS + SVM
# ---------------------------------------------------------------------------
embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
emb_tr = np.array(list(embedder.embed(X_tr.tolist())))
emb_te = np.array(list(embedder.embed(X_te.tolist())))
svc = CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)
svc.fit(emb_tr, y_tr, sample_weight=sample_weight)
probs_b = aligned_probs(svc, emb_te)
report("B. Embeddings + SVM", probs_b)

# ---------------------------------------------------------------------------
# BLEND 50/50
# ---------------------------------------------------------------------------
pred = report("Blend A+B (50/50)", 0.5 * probs_a + 0.5 * probs_b)
print()
print(classification_report(y_te, pred, digits=3))
