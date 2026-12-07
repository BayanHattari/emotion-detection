#!/usr/bin/env sh
# Reproduce every number and figure in the paper (about 15 minutes on a laptop CPU).
set -e
python src/data_prep.py                       # shared preprocessing
python src/train_logreg.py                    # Pair 2: TF-IDF + Logistic Regression
python src/train_lstm.py                      # Pair 1: BiLSTM (NumPy, from scratch)
python src/train_logreg.py --keep-stopwords   # ablation
python src/train_lstm.py --keep-stopwords     # ablation
python src/analyze.py                         # joint comparison + figures
