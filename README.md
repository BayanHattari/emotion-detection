# Emotion Detection from Text — TF-IDF + Logistic Regression vs. BiLSTM

CPCS 433 (Machine Learning) course project, Group 15, King Abdulaziz University.
Aisha Mughrbil · Jana Alsaaq · Bayan Hattari · Wesal Aljohani

We classify Reddit comments into **28 emotion labels** (27 emotions + neutral; a
comment can carry several) on the **GoEmotions** dataset, and compare two approaches
trained on exactly the same data and evaluated with exactly the same code:

| Pair | Model | Implementation |
|---|---|---|
| Pair 1 | Word embeddings + **Bidirectional LSTM** + sigmoid output | written **from scratch in NumPy** (forward pass, back-propagation through time, Adam), verified with a numerical gradient check |
| Pair 2 | **TF-IDF** (uni+bi-grams) + **One-vs-Rest Logistic Regression** | scikit-learn |

## Results (official GoEmotions test split, 5,427 comments)

| Model | Micro-F1 | Macro-F1 | Exact match | Train time |
|---|---|---|---|---|
| TF-IDF + LogReg | **0.530** | **0.454** | 0.340 | 4 s |
| BiLSTM (NumPy) | 0.502 | 0.390 | **0.346** | 227 s |
| BiLSTM, stop words kept (ablation) | 0.522 | 0.434 | 0.349 | — |

Full numbers: `results/comparison.json`. Figures: `results/figures/`.

## Repository layout

```
data/raw/            official GoEmotions train/dev/test TSVs + emotions.txt
src/data_prep.py     shared cleaning + multi-hot labels  -> data/processed/*.pkl
src/evaluate.py      shared metrics + per-emotion threshold tuning (validation only)
src/train_logreg.py  Pair 2 model
src/lstm_numpy.py    BiLSTM layer, classifier, Adam, gradient check
src/train_lstm.py    Pair 1 training / evaluation
src/analyze.py       joint comparison, bootstrap CI, failure cases, figures
notebooks/           full_project.ipynb (all code inline, Colab outputs), pair2_logreg.ipynb,
                     colab_full_run.ipynb (complete re-run of every script on Google Colab)
results/             metrics (JSON), predictions (NPY), training logs, figures
run_all.sh           reproduces everything
```

## How to reproduce

Requires Python 3.9+ and only CPU (no GPU, no TensorFlow/PyTorch).

```bash
pip install -r requirements.txt
sh run_all.sh          # ~15 min on a laptop CPU
```

Or step by step:

```bash
python src/data_prep.py
python src/train_logreg.py
python src/train_lstm.py
python src/analyze.py
```

All random seeds are fixed (42). On the same machine, re-running reproduces every metric exactly.
Logistic Regression gives identical results on any machine. The BiLSTM can differ slightly on
another machine (e.g. Google Colab gives macro-F1 0.407 instead of 0.390) because float32 rounding
differs between CPUs and math libraries and the small differences grow during training. Across
seeds and machines the BiLSTM stays between 0.390 and 0.408, always well below Logistic Regression
(see paper, Section VI-D; Colab re-run: `results/colab_runs.json`). Extra seeds: `python src/train_lstm.py --seed 1`.

## Design decisions (short version)

- **Official splits (80/10/10)** instead of a fresh 70/15/15 split, so our numbers are directly comparable with the GoEmotions paper.
- **Stop words removed except negations** ("not", "no", "never", ...) because negations flip emotion. The ablation shows the LSTM still prefers seeing all words.
- **Thresholds tuned per emotion on the validation split** (never on test); `class_weight="balanced"` for Logistic Regression to help rare emotions.
- **Macro-F1 is the main metric** because the labels are very imbalanced (neutral: 14,219 training comments, grief: 77).

## Data source

Demszky et al., "GoEmotions: A Dataset of Fine-Grained Emotions", ACL 2020.
Data from https://github.com/google-research/google-research/tree/master/goemotions (Apache 2.0).
