"""
Pair 1 — Word Embeddings + Bidirectional LSTM (deep learning approach).

Uses the from-scratch NumPy implementation in lstm_numpy.py, so it runs on any
CPU without TensorFlow / PyTorch. Same cleaned text, same splits and the same
evaluation code as the Logistic Regression model.

Steps: build vocabulary from train -> integer sequences + padding ->
train with Adam, early stopping on validation macro-F1 -> tune thresholds on
validation -> evaluate once on test.
Run:  python src/train_lstm.py            (about 15-25 min on a laptop CPU)
"""
import os
import argparse
import json
import time
import pickle
from collections import Counter
import numpy as np

from lstm_numpy import BiLSTMClassifier, Adam, gradient_check
from evaluate import tune_thresholds, predict, summary, per_label_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")

CONFIG = dict(seed=42, min_freq=2, max_len=30, emb_dim=100, hidden=64, dropout=0.3,
              lr=2e-3, batch_size=64, max_epochs=12, patience=3, clip=5.0)


def load(split):
    with open(os.path.join(PROC, f"{split}.pkl"), "rb") as f:
        return pickle.load(f)


def build_vocab(texts, min_freq):
    counts = Counter(w for t in texts for w in t.split())
    words = sorted(w for w, c in counts.items() if c >= min_freq)
    return {w: i + 2 for i, w in enumerate(words)}             # 0 = PAD, 1 = OOV


def encode(texts, vocab, max_len):
    """Words -> ids, truncated / right-padded to max_len. Empty comments get one OOV token."""
    X = np.zeros((len(texts), max_len), dtype=np.int64)
    for r, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in t.split()][:max_len] or [1]
        X[r, :len(ids)] = ids
    return X


def batches(X, Y, batch_size, rng):
    """Length-bucketed shuffled batches: similar lengths together, so each batch is
    trimmed to its own longest sequence (much faster than always using max_len)."""
    lengths = (X > 0).sum(1)
    order = np.argsort(lengths + rng.random(len(X)))            # sort by length, random tie-break
    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(chunks)
    for idx in chunks:
        T = lengths[idx].max()
        yield X[idx, :T], Y[idx]


def predict_proba(model, X):
    lengths = (X > 0).sum(1)
    order = np.argsort(lengths)
    probs = np.zeros((len(X), model.Wo.shape[1]), dtype=np.float32)
    for s in range(0, len(X), 512):
        idx = order[s:s + 512]
        probs[idx] = model.predict_proba(X[idx, :lengths[idx].max()])
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-stopwords", action="store_true",
                    help="ablation: use text with stop words kept")
    ap.add_argument("--seed", type=int, default=CONFIG["seed"],
                    help="random seed (weights, dropout, batch order)")
    args = ap.parse_args()
    field = "clean_keep" if args.keep_stopwords else "clean"
    suffix = "_keepstop" if args.keep_stopwords else ""
    if args.seed != CONFIG["seed"]:
        CONFIG["seed"] = args.seed
        suffix += f"_seed{args.seed}"
    cfg = CONFIG
    print(f"gradient check (max relative error): {gradient_check():.1e}")
    tr, dv, te = load("train"), load("dev"), load("test")
    emotions = tr["emotions"]
    vocab = build_vocab(tr[field], cfg["min_freq"])
    Xtr, Xdv, Xte = (encode(d[field], vocab, cfg["max_len"]) for d in (tr, dv, te))
    Ytr = tr["Y"].astype(np.float32)
    print(f"vocabulary: {len(vocab) + 2} tokens | OOV rate test: "
          f"{(Xte == 1).sum() / (Xte > 0).sum():.2%}")

    model = BiLSTMClassifier(len(vocab) + 2, len(emotions), cfg["emb_dim"], cfg["hidden"],
                             cfg["dropout"], cfg["seed"])
    opt = Adam(model.params(), lr=cfg["lr"], clip=cfg["clip"])
    rng = np.random.default_rng(cfg["seed"])

    history, best, best_params, wait = [], -1.0, None, 0
    t_start = time.perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        t0, losses = time.perf_counter(), []
        for xb, yb in batches(Xtr, Ytr, cfg["batch_size"], rng):
            logits = model.forward(xb, train=True)
            losses.append(model.loss_and_backward(logits, yb))
            opt.step(model.params(), model.grads())
        p_dv = predict_proba(model, Xdv)
        val_loss = float(-np.mean(np.sum(dv["Y"] * np.log(p_dv + 1e-7)
                                         + (1 - dv["Y"]) * np.log(1 - p_dv + 1e-7), 1)))
        val_f1 = summary(dv["Y"], predict(p_dv, tune_thresholds(dv["Y"], p_dv)))["macro_f1"]
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_loss=val_loss,
                            val_macro_f1=val_f1, seconds=time.perf_counter() - t0))
        print(f"epoch {epoch:2d} | train loss {np.mean(losses):.4f} | val loss {val_loss:.4f} | "
              f"val macro-F1 {val_f1:.4f} | {time.perf_counter() - t0:.0f}s", flush=True)
        if val_f1 > best:
            best, wait = val_f1, 0
            best_params = {k: v.copy() for k, v in model.params().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                print("early stopping")
                break
    train_time = time.perf_counter() - t_start

    for k, v in model.params().items():                         # restore best epoch
        v[...] = best_params[k]

    th = tune_thresholds(dv["Y"], predict_proba(model, Xdv))
    t0 = time.perf_counter()
    p_te = predict_proba(model, Xte)
    test_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    for r in range(200):                                        # single-sentence latency
        L = max(1, int((Xte[r] > 0).sum()))
        model.predict_proba(Xte[r:r + 1, :L])
    single_ms = (time.perf_counter() - t0) / 200 * 1000

    y_pred = predict(p_te, th)
    res = summary(te["Y"], y_pred)
    n_params = int(sum(v.size for v in model.params().values()))
    res.update(config=cfg, vocab_size=len(vocab) + 2, n_params=n_params,
               best_epoch=int(np.argmax([h["val_macro_f1"] for h in history]) + 1),
               history=history, train_time_s=train_time, test_time_s=test_time,
               single_sentence_ms=single_ms,
               per_label_f1=dict(zip(emotions, per_label_f1(te["Y"], y_pred).tolist())),
               thresholds=dict(zip(emotions, th.tolist())))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (dict, list))}, indent=2))

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"lstm_results{suffix}.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.save(os.path.join(RES, f"lstm_test_probs{suffix}.npy"), p_te)
    np.save(os.path.join(RES, f"lstm_test_pred{suffix}.npy"), y_pred)


if __name__ == "__main__":
    main()
