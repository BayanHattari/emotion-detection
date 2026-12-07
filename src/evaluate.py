"""
Shared evaluation utilities so both models are scored in exactly the same way.

Multi-label setting: each model outputs a probability per emotion; a label is
predicted when its probability >= a threshold. Thresholds are tuned per
emotion on the *validation* split only (never on test), then frozen.
"""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def tune_thresholds(y_true, probs, grid=np.arange(0.05, 0.95, 0.01)):
    """Pick, for every emotion, the threshold that maximises its F1 on validation."""
    n_labels = y_true.shape[1]
    th = np.full(n_labels, 0.5)
    for j in range(n_labels):
        best = -1.0
        for t in grid:
            f = f1_score(y_true[:, j], probs[:, j] >= t, zero_division=0)
            if f > best:
                best, th[j] = f, t
    return th


def predict(probs, thresholds):
    """Apply thresholds; if no emotion passes, fall back to the most likely one
    (every GoEmotions comment has at least one label)."""
    pred = (probs >= thresholds).astype(int)
    empty = pred.sum(1) == 0
    pred[empty, probs[empty].argmax(1)] = 1
    return pred


def summary(y_true, y_pred):
    """Headline metrics reported in the paper."""
    return {
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "micro_precision": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        # exact-match: all 28 labels must be right
        "subset_accuracy": float((y_true == y_pred).all(1).mean()),
    }


def per_label_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average=None, zero_division=0)
