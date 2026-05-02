"""
Optimized Sentiment Model Training Script
- Trains on Sentiment140 dataset
- Saves model.pkl and vectorizer.pkl alongside app.py
- Improved pipeline: balanced classes, bigrams, calibrated probabilities
"""

import os
import pickle
import re
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

# ─────────────────────────────────────────
# CONFIG — edit these paths as needed
# ─────────────────────────────────────────
DATASET_PATH = r"C:\Users\shipr\Downloads\training.1600000.processed.noemoticon.csv"
# Output goes next to this script (same folder as app.py)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_SIZE = 80_000   # increase for better accuracy, decrease for faster training

# ─────────────────────────────────────────
# STOPWORDS
# ─────────────────────────────────────────
STOP_WORDS = set("""
i me my myself we our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their
theirs themselves what which who whom this that these those am is are
was were be been being have has had having do does did doing a an the
and but if or because as until while of at by for with about against
between into through during before after above below to from up down
in out on off over under again further then once here there when where
why how all both each few more most other some such no nor not only own
same so than too very can will just don should now
""".split())

# ─────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────
def preprocess(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]
    return " ".join(words)

# ─────────────────────────────────────────
# LOAD & SAMPLE DATASET
# ─────────────────────────────────────────
def load_dataset() -> pd.DataFrame:
    print("📂 Loading Sentiment140 dataset...")
    df = pd.read_csv(DATASET_PATH, encoding="latin-1", header=None)
    df = df[[0, 5]]
    df.columns = ["sentiment", "text"]
    df["sentiment"] = df["sentiment"].map({0: "negative", 4: "positive"})
    df = df.dropna()
    print(f"   Full dataset size: {len(df):,}")
    df = df.sample(SAMPLE_SIZE, random_state=42)
    print(f"   Using sample:      {len(df):,}")
    return df

# ─────────────────────────────────────────
# TRAIN & SAVE
# ─────────────────────────────────────────
def train():
    df = load_dataset()

    print("⚙️  Preprocessing text...")
    df["processed"] = df["text"].apply(preprocess)

    X = df["processed"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🔤  Vectorizing with TF-IDF (unigrams + bigrams)...")
    vectorizer = TfidfVectorizer(
        max_features=10_000,
        ngram_range=(1, 2),
        sublinear_tf=True,       # log-scale TF → reduces impact of very frequent terms
        min_df=3,
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    print("🤖  Training Logistic Regression...")
    base_model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced",
        n_jobs=-1,
    )
    base_model.fit(X_train_vec, y_train)

    # Calibrate probabilities so confidence values are reliable
    print("📐  Calibrating probabilities (Platt scaling)...")
    model = CalibratedClassifierCV(base_model, cv=5, method="sigmoid")
    model.fit(X_train_vec, y_train)

    # ── Evaluation ──────────────────────────
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
    print(classification_report(y_test, y_pred))

    # ── Save ────────────────────────────────
    model_path = os.path.join(OUT_DIR, "model.pkl")
    vec_path   = os.path.join(OUT_DIR, "vectorizer.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\n💾  Saved model     → {model_path}")
    print(f"💾  Saved vectorizer→ {vec_path}")
    print("\n🚀  You can now start app.py — the model is ready!")

if __name__ == "__main__":
    train()