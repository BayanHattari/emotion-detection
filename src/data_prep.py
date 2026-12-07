"""
Shared data preparation for both pairs (Section 3.3 of the project framework).

Steps
-----
1. Load the official GoEmotions train / dev / test splits (Demszky et al., 2020).
2. Clean the raw Reddit comments: lowercase, strip URLs, keep the [NAME] /
   [RELIGION] placeholders as single tokens, drop special characters and
   extra spaces, and remove English stop words *except* negations
   (e.g. "not", "no", "never"), because negations flip emotion.
3. Encode the comma-separated label ids as 28-dim multi-hot vectors.
4. Save the processed splits to data/processed/*.pkl so that both models
   train and test on exactly the same samples.

Run:  python src/data_prep.py
"""
import os
import re
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")

with open(os.path.join(RAW, "emotions.txt")) as f:
    EMOTIONS = [line.strip() for line in f if line.strip()]
N_LABELS = len(EMOTIONS)  # 28 = 27 emotions + neutral

# Negations and intensity words carry emotional meaning, so we keep them.
KEEP_WORDS = {"not", "no", "nor", "never", "nothing", "nobody", "none",
              "very", "too", "against", "cannot", "but"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP_WORDS

URL_RE = re.compile(r"https?://\S+|www\.\S+")
PLACEHOLDER_RE = re.compile(r"\[(name|religion)\]")
NON_ALPHA_RE = re.compile(r"[^a-z' ]+")
SPACES_RE = re.compile(r"\s+")


def clean_text(text: str, remove_stop_words: bool = True) -> str:
    """Normalise one Reddit comment into a space-separated token string."""
    t = text.lower()
    t = URL_RE.sub(" ", t)
    t = PLACEHOLDER_RE.sub(lambda m: f" {m.group(1)}token ", t)   # [NAME] -> nametoken
    t = t.replace("n't", " not")                                   # don't -> do not
    t = NON_ALPHA_RE.sub(" ", t)
    t = t.replace("'", "")
    tokens = [w for w in SPACES_RE.split(t)
              if w and not (remove_stop_words and w in STOP_WORDS)]
    return " ".join(tokens)


def to_multi_hot(label_str: str) -> np.ndarray:
    """'2,27' -> 28-dim 0/1 vector."""
    y = np.zeros(N_LABELS, dtype=np.int8)
    for idx in label_str.split(","):
        y[int(idx)] = 1
    return y


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW, f"{name}.tsv"), sep="\t", header=None,
                     names=["text", "labels", "id"], quoting=3)
    df["clean"] = df["text"].astype(str).map(clean_text)
    # ablation variant: same cleaning but stop words kept (used in Section VI of the paper)
    df["clean_keep"] = df["text"].astype(str).map(lambda x: clean_text(x, remove_stop_words=False))
    return df


def main():
    os.makedirs(OUT, exist_ok=True)
    stats = {}
    for split in ["train", "dev", "test"]:
        df = load_split(split)
        Y = np.stack(df["labels"].astype(str).map(to_multi_hot).values)
        empty = (df["clean"].str.len() == 0).sum()
        stats[split] = dict(n=len(df), empty_after_cleaning=int(empty),
                            multi_label_pct=float((Y.sum(1) > 1).mean() * 100))
        with open(os.path.join(OUT, f"{split}.pkl"), "wb") as f:
            pickle.dump({"text": df["text"].tolist(), "clean": df["clean"].tolist(),
                         "clean_keep": df["clean_keep"].tolist(),
                         "Y": Y, "emotions": EMOTIONS}, f)
        print(f"{split:5s}: {len(df):6d} samples | {empty} empty after cleaning | "
              f"{stats[split]['multi_label_pct']:.1f}% multi-label")
    with open(os.path.join(OUT, "stats.pkl"), "wb") as f:
        pickle.dump(stats, f)


if __name__ == "__main__":
    main()
