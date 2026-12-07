"""
Pair 2 — TF-IDF + One-vs-Rest Logistic Regression (traditional ML baseline).

Pipeline: cleaned text -> TF-IDF (unigrams + bigrams) -> 28 independent binary
Logistic Regression classifiers (One-vs-Rest) -> per-emotion threshold.

The regularisation strength C is chosen on the validation split by macro-F1.
Run:  python src/train_logreg.py
"""
import os
import argparse
import json
import time
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from evaluate import tune_thresholds, predict, summary, per_label_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
SEED = 42


def load(split):
    with open(os.path.join(PROC, f"{split}.pkl"), "rb") as f:
        return pickle.load(f)


def build_model(C):
    # class_weight="balanced" up-weights rare emotions (grief, pride, relief ...)
    base = LogisticRegression(C=C, solver="liblinear", class_weight="balanced",
                              max_iter=1000, random_state=SEED)
    return OneVsRestClassifier(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-stopwords", action="store_true",
                    help="ablation: use text with stop words kept")
    args = ap.parse_args()
    field = "clean_keep" if args.keep_stopwords else "clean"
    suffix = "_keepstop" if args.keep_stopwords else ""
    tr, dv, te = load("train"), load("dev"), load("test")
    emotions = tr["emotions"]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                          sublinear_tf=True)
    Xtr = vec.fit_transform(tr[field])      # fit on train only
    Xdv, Xte = vec.transform(dv[field]), vec.transform(te[field])
    print(f"TF-IDF features: {Xtr.shape[1]}")

    # ---- hyper-parameter search on validation ----
    search = {}
    for C in [0.25, 0.5, 1.0, 2.0, 4.0]:
        m = build_model(C).fit(Xtr, tr["Y"])
        p = m.predict_proba(Xdv)
        th = tune_thresholds(dv["Y"], p)
        search[C] = summary(dv["Y"], predict(p, th))["macro_f1"]
        print(f"C={C:<5} val macro-F1={search[C]:.4f}")
    best_C = max(search, key=search.get)

    # ---- final model ----
    t0 = time.perf_counter()
    model = build_model(best_C).fit(Xtr, tr["Y"])
    train_time = time.perf_counter() - t0

    th = tune_thresholds(dv["Y"], model.predict_proba(Xdv))
    t0 = time.perf_counter()
    p_te = model.predict_proba(Xte)
    test_time = time.perf_counter() - t0

    # single-sentence latency (vectorise + predict), averaged over 200 comments
    t0 = time.perf_counter()
    for s in te[field][:200]:
        model.predict_proba(vec.transform([s]))
    single_ms = (time.perf_counter() - t0) / 200 * 1000

    y_pred = predict(p_te, th)
    res = summary(te["Y"], y_pred)
    res.update(best_C=best_C, val_search={str(k): v for k, v in search.items()},
               n_features=Xtr.shape[1], train_time_s=train_time,
               test_time_s=test_time, single_sentence_ms=single_ms,
               per_label_f1=dict(zip(emotions, per_label_f1(te["Y"], y_pred).tolist())),
               thresholds=dict(zip(emotions, th.tolist())))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=2))

    # most indicative words per emotion (interpretability)
    vocab = np.array(vec.get_feature_names_out())
    top = {e: vocab[np.argsort(est.coef_[0])[-8:][::-1]].tolist()
           for e, est in zip(emotions, model.estimators_)}
    res["top_words"] = top

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"logreg_results{suffix}.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.save(os.path.join(RES, f"logreg_test_probs{suffix}.npy"), p_te)
    np.save(os.path.join(RES, f"logreg_test_pred{suffix}.npy"), y_pred)


if __name__ == "__main__":
    main()
