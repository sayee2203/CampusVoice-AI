"""Train a topic classifier: TF-IDF + Logistic Regression and Linear SVM, then compare.
Usage: python train_classifier.py sample_feedback.csv
CSV needs columns: feedback, topic  (add 'sentiment' to train a sentiment model the same way)."""
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

df = pd.read_csv(sys.argv[1]).dropna(subset=["feedback", "topic"])
X_tr, X_te, y_tr, y_te = train_test_split(df["feedback"], df["topic"], test_size=0.25,
                                          random_state=42, stratify=df["topic"])
models = {
    "logreg": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words="english"),
                            LogisticRegression(max_iter=1000)),
    "linear_svm": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words="english"), LinearSVC()),
}
best, best_f1 = None, -1
for name, m in models.items():
    m.fit(X_tr, y_tr)
    rep = classification_report(y_te, m.predict(X_te), output_dict=True, zero_division=0)
    print(f"\n=== {name} ===")
    print(classification_report(y_te, m.predict(X_te), zero_division=0))
    if rep["macro avg"]["f1-score"] > best_f1:
        best, best_f1 = (name, m), rep["macro avg"]["f1-score"]
print(f"Best model: {best[0]} (macro F1 = {best_f1:.2f})")
joblib.dump(best[1], "topic_classifier.joblib")
