"""
Joint comparison of both models (Section 3.5 of the project framework).

Produces
--------
results/comparison.json         headline table, bootstrap CIs, agreement stats, ablation
results/failure_cases.json      example comments each model gets wrong
results/figures/*.png           figures used in the paper

Run after both training scripts:  python src/analyze.py
"""
import os
import json
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC, RES = os.path.join(ROOT, "data", "processed"), os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")

# Two-series palette (validated: CVD dE 27.5, contrast >= 3:1 on white)
C_LR, C_LSTM = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def load_json(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def bootstrap_macro_f1_diff(y, p_a, p_b, n=1000, seed=0):
    """Paired bootstrap over test comments: 95% CI of macro-F1(a) - macro-F1(b)."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs.append(f1_score(y[idx], p_a[idx], average="macro", zero_division=0)
                     - f1_score(y[idx], p_b[idx], average="macro", zero_division=0))
    diffs = np.array(diffs)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float((diffs <= 0).mean())


def main():
    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(PROC, "test.pkl"), "rb") as f:
        te = pickle.load(f)
    with open(os.path.join(PROC, "train.pkl"), "rb") as f:
        tr = pickle.load(f)
    emotions, Y = te["emotions"], te["Y"]
    lr, ls = load_json("logreg_results.json"), load_json("lstm_results.json")
    p_lr = np.load(os.path.join(RES, "logreg_test_pred.npy"))
    p_ls = np.load(os.path.join(RES, "lstm_test_pred.npy"))
    train_freq = tr["Y"].sum(0)

    # ---------------- headline comparison + significance ----------------
    lo, hi, p = bootstrap_macro_f1_diff(Y, p_lr, p_ls)
    exact_lr, exact_ls = (p_lr == Y).all(1), (p_ls == Y).all(1)
    comp = {
        "logreg": {k: lr[k] for k in ["micro_f1", "macro_f1", "weighted_f1", "micro_precision",
                                      "micro_recall", "macro_precision", "macro_recall",
                                      "subset_accuracy", "train_time_s", "test_time_s",
                                      "single_sentence_ms"]},
        "lstm": {k: ls[k] for k in ["micro_f1", "macro_f1", "weighted_f1", "micro_precision",
                                    "micro_recall", "macro_precision", "macro_recall",
                                    "subset_accuracy", "train_time_s", "test_time_s",
                                    "single_sentence_ms", "n_params", "best_epoch"]},
        "macro_f1_diff_lr_minus_lstm_95ci": [lo, hi],
        "bootstrap_p_lr_not_better": p,
        "agreement": {
            "both_exact": float((exact_lr & exact_ls).mean()),
            "only_lr_exact": float((exact_lr & ~exact_ls).mean()),
            "only_lstm_exact": float((~exact_lr & exact_ls).mean()),
            "neither_exact": float((~exact_lr & ~exact_ls).mean()),
        },
    }
    comp["logreg"]["n_params"] = int(lr["n_features"] * len(emotions) + len(emotions))

    # rare vs frequent emotions
    rare = train_freq < 1000
    f_lr = np.array([lr["per_label_f1"][e] for e in emotions])
    f_ls = np.array([ls["per_label_f1"][e] for e in emotions])
    comp["rare_emotions"] = [e for e, r in zip(emotions, rare) if r]
    comp["mean_f1_rare"] = {"logreg": float(f_lr[rare].mean()), "lstm": float(f_ls[rare].mean())}
    comp["mean_f1_frequent"] = {"logreg": float(f_lr[~rare].mean()), "lstm": float(f_ls[~rare].mean())}
    comp["lstm_wins"] = [e for e in emotions if ls["per_label_f1"][e] > lr["per_label_f1"][e]]
    comp["corr_f1_logfreq"] = {
        "logreg": float(np.corrcoef(np.log(train_freq), f_lr)[0, 1]),
        "lstm": float(np.corrcoef(np.log(train_freq), f_ls)[0, 1])}

    # ablation (stop-word removal), if those runs exist
    abl = {}
    for model in ["logreg", "lstm"]:
        path = os.path.join(RES, f"{model}_results_keepstop.json")
        if os.path.exists(path):
            r = load_json(f"{model}_results_keepstop.json")
            abl[model] = {"micro_f1": r["micro_f1"], "macro_f1": r["macro_f1"]}
    comp["ablation_keep_stopwords"] = abl

    # negation subset: comments whose raw text contains a negation word
    neg = np.array([any(w in t.lower().split() for w in ["not", "no", "never", "don't", "didn't",
                                                         "isn't", "can't", "won't", "doesn't"])
                    for t in te["text"]])
    comp["negation_subset"] = {
        "n": int(neg.sum()),
        "logreg_macro_f1": float(f1_score(Y[neg], p_lr[neg], average="macro", zero_division=0)),
        "lstm_macro_f1": float(f1_score(Y[neg], p_ls[neg], average="macro", zero_division=0)),
        "logreg_micro_f1": float(f1_score(Y[neg], p_lr[neg], average="micro", zero_division=0)),
        "lstm_micro_f1": float(f1_score(Y[neg], p_ls[neg], average="micro", zero_division=0)),
    }
    with open(os.path.join(RES, "comparison.json"), "w") as f:
        json.dump(comp, f, indent=2)
    print(json.dumps(comp, indent=2))

    # ---------------- failure cases ----------------
    def names(v):
        return [emotions[j] for j in np.where(v)[0]]
    cases = {"lstm_right_lr_wrong": [], "lr_right_lstm_wrong": [], "both_wrong": []}
    for i in range(len(Y)):
        key = ("lstm_right_lr_wrong" if exact_ls[i] and not exact_lr[i] else
               "lr_right_lstm_wrong" if exact_lr[i] and not exact_ls[i] else
               "both_wrong" if not exact_lr[i] and not exact_ls[i] else None)
        if key and len(cases[key]) < 25 and 4 <= len(te["text"][i].split()) <= 18:
            cases[key].append({"text": te["text"][i], "true": names(Y[i]),
                               "logreg": names(p_lr[i]), "lstm": names(p_ls[i])})
    with open(os.path.join(RES, "failure_cases.json"), "w") as f:
        json.dump(cases, f, indent=2)

    # ---------------- Figure 1: label distribution ----------------
    order = np.argsort(train_freq)
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    ax.barh(np.arange(len(emotions)), train_freq[order], color=C_LR, height=0.7)
    ax.set_yticks(np.arange(len(emotions)), [emotions[i] for i in order], fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlabel("Training comments with label (log scale)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for i, idx in enumerate(order):
        ax.text(train_freq[idx] * 1.08, i, f"{train_freq[idx]:,}", va="center", fontsize=5.5, color=INK2)
    ax.set_xlim(50, 40000)
    fig.savefig(os.path.join(FIG, "label_distribution.png"))
    plt.close(fig)

    # ---------------- Figure 2: LSTM learning curves ----------------
    h = ls["history"]
    ep = [r["epoch"] for r in h]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.6))
    a1.plot(ep, [r["train_loss"] for r in h], color=C_LR, lw=1.5, marker="o", ms=3, label="Train")
    a1.plot(ep, [r["val_loss"] for r in h], color=C_LSTM, lw=1.5, marker="s", ms=3, label="Validation")
    a1.set_xlabel("Epoch"); a1.set_ylabel("BCE loss")
    a1.legend(frameon=False, fontsize=6)
    a2.plot(ep, [r["val_macro_f1"] for r in h], color=C_LSTM, lw=1.5, marker="s", ms=3)
    a2.axvline(ls["best_epoch"], color=INK2, lw=0.8, ls="--")
    a2.text(ls["best_epoch"] + 0.15, min(r["val_macro_f1"] for r in h) + 0.01, "best", fontsize=6, color=INK2)
    a2.set_xlabel("Epoch"); a2.set_ylabel("Val. macro-F1")
    for a in (a1, a2):
        a.grid(color=GRID, linewidth=0.6); a.set_axisbelow(True); a.set_xticks(ep)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, "lstm_learning_curves.png"))
    plt.close(fig)

    # ---------------- Figure 3: per-emotion F1 ----------------
    fig, ax = plt.subplots(figsize=(7.1, 2.3))
    order = np.argsort(-train_freq)
    x = np.arange(len(emotions))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, f_lr[order], w, color=C_LR, label="TF-IDF + LogReg")
    ax.bar(x + w / 2 + 0.01, f_ls[order], w, color=C_LSTM, label="BiLSTM")
    ax.set_xticks(x, [emotions[i] for i in order], rotation=55, ha="right", fontsize=6.5)
    ax.set_ylabel("Test F1")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=7)
    ax.set_xlim(-0.6, len(emotions) - 0.4)
    ax.annotate("← more training examples", xy=(0, 0.93), fontsize=6.5, color=INK2)
    fig.savefig(os.path.join(FIG, "per_emotion_f1.png"))
    plt.close(fig)

    # ---------------- Figure 4: F1 vs label frequency ----------------
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.scatter(train_freq, f_lr, s=16, color=C_LR, edgecolor="white", linewidth=0.6, label="TF-IDF + LogReg", zorder=3)
    ax.scatter(train_freq, f_ls, s=16, color=C_LSTM, marker="s", edgecolor="white", linewidth=0.6, label="BiLSTM", zorder=3)
    for j, e in enumerate(emotions):
        if e in {"grief", "gratitude", "neutral", "relief", "amusement", "pride"}:
            ax.annotate(e, (train_freq[j], max(f_lr[j], f_ls[j])), xytext=(3, 3),
                        textcoords="offset points", fontsize=5.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Training examples per emotion (log scale)")
    ax.set_ylabel("Test F1")
    ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    fig.savefig(os.path.join(FIG, "f1_vs_frequency.png"))
    plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
