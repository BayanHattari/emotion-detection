"""
A from-scratch Bidirectional LSTM text classifier written in NumPy (Pair 1).

Architecture
------------
token ids (B, T)
  -> Embedding (V x E)
  -> forward LSTM  and  backward LSTM   (hidden size H each)
  -> concatenate hidden states per time step  (B, T, 2H)
  -> masked max-pooling over time            (B, 2H)
  -> Dropout
  -> Dense (2H -> 28) + Sigmoid              (independent probability per emotion)

Loss: binary cross-entropy summed over the 28 emotions, averaged over the batch.
Optimiser: Adam with global gradient-norm clipping.

Every forward step caches what the backward pass needs; backward() implements
back-propagation through time (BPTT) by hand. `gradient_check()` compares the
analytic gradients with numerical finite differences to prove they are correct.
"""
import numpy as np


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))   # numerically stable form


class LSTMLayer:
    """One direction of an LSTM. Gate order inside W / b: input, forget, output, candidate."""

    def __init__(self, n_in, n_hidden, rng, dtype):
        self.H = n_hidden
        scale = np.sqrt(1.0 / (n_in + n_hidden))
        self.W = (rng.standard_normal((n_in + n_hidden, 4 * n_hidden)) * scale).astype(dtype)
        self.b = np.zeros(4 * n_hidden, dtype=dtype)
        self.b[n_hidden:2 * n_hidden] = 1.0   # forget-gate bias = 1 helps remember early

    def forward(self, x, mask):
        """x: (B, T, n_in), mask: (B, T) with 1 for real tokens. Returns all h_t (B, T, H)."""
        B, T, _ = x.shape
        H = self.H
        h = np.zeros((B, H), x.dtype)
        c = np.zeros((B, H), x.dtype)
        hs = np.zeros((B, T, H), x.dtype)
        self.cache = []
        for t in range(T):
            m = mask[:, t:t + 1]
            xh = np.concatenate([x[:, t], h], axis=1)
            z = xh @ self.W + self.b
            i, f, o = sigmoid(z[:, :H]), sigmoid(z[:, H:2 * H]), sigmoid(z[:, 2 * H:3 * H])
            g = np.tanh(z[:, 3 * H:])
            c_new = f * c + i * g
            tc = np.tanh(c_new)
            h_new = o * tc
            self.cache.append((xh, i, f, o, g, c, tc, m))
            # padded positions keep the previous state unchanged
            c = m * c_new + (1 - m) * c
            h = m * h_new + (1 - m) * h
            hs[:, t] = h
        return hs

    def backward(self, dhs):
        """dhs: gradient of the loss w.r.t. every h_t (B, T, H). Returns dx (B, T, n_in)."""
        B, T, H = dhs.shape
        n_in = self.W.shape[0] - H
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        dx = np.zeros((B, T, n_in), dhs.dtype)
        dh_next = np.zeros((B, H), dhs.dtype)
        dc_next = np.zeros((B, H), dhs.dtype)
        for t in reversed(range(T)):
            xh, i, f, o, g, c_prev, tc, m = self.cache[t]
            dh = dhs[:, t] + dh_next
            dh_new = m * dh                                  # grad to the fresh h_t
            dc_new = m * dc_next + dh_new * o * (1 - tc ** 2)
            do = dh_new * tc
            di = dc_new * g
            dg = dc_new * i
            df = dc_new * c_prev
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f),
                                 do * o * (1 - o), dg * (1 - g ** 2)], axis=1)
            dW += xh.T @ dz
            db += dz.sum(0)
            dxh = dz @ self.W.T
            dx[:, t] = dxh[:, :n_in]
            dh_next = dxh[:, n_in:] + (1 - m) * dh           # through z, and through the "carry" path
            dc_next = dc_new * f + (1 - m) * dc_next
        self.grads = {"W": dW, "b": db}
        return dx


class BiLSTMClassifier:
    def __init__(self, vocab_size, n_labels, emb_dim=100, hidden=64, dropout=0.3,
                 seed=42, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.dtype = dtype
        self.dropout = dropout
        self.E = (rng.standard_normal((vocab_size, emb_dim)) * 0.1).astype(dtype)
        self.E[0] = 0.0                                         # padding vector
        self.fwd = LSTMLayer(emb_dim, hidden, rng, dtype)
        self.bwd = LSTMLayer(emb_dim, hidden, rng, dtype)
        self.Wo = (rng.standard_normal((2 * hidden, n_labels)) * np.sqrt(1 / (2 * hidden))).astype(dtype)
        self.bo = np.zeros(n_labels, dtype)

    # ---------- parameters (for the optimiser) ----------
    def params(self):
        return {"E": self.E, "fW": self.fwd.W, "fb": self.fwd.b, "bW": self.bwd.W,
                "bb": self.bwd.b, "Wo": self.Wo, "bo": self.bo}

    def grads(self):
        return {"E": self.dE, "fW": self.fwd.grads["W"], "fb": self.fwd.grads["b"],
                "bW": self.bwd.grads["W"], "bb": self.bwd.grads["b"], "Wo": self.dWo, "bo": self.dbo}

    @staticmethod
    def reverse_ids(ids, lengths):
        """Reverse only the real tokens of each sequence (padding stays at the end)."""
        rev = np.zeros_like(ids)
        for k, L in enumerate(lengths):
            rev[k, :L] = ids[k, :L][::-1]
        return rev

    # ---------- forward ----------
    def forward(self, ids, train=False):
        mask = (ids > 0).astype(self.dtype)
        lengths = mask.sum(1).astype(int)
        ids_rev = self.reverse_ids(ids, lengths)
        hf = self.fwd.forward(self.E[ids], mask)
        hb = self.bwd.forward(self.E[ids_rev], mask)
        hcat = np.concatenate([hf, hb], axis=2)                  # (B, T, 2H)
        masked = np.where(mask[:, :, None] > 0, hcat, -np.inf)
        arg = masked.argmax(1)                                   # (B, 2H) position of the max
        pooled = np.take_along_axis(hcat, arg[:, None, :], axis=1)[:, 0]
        if train and self.dropout > 0:
            keep = (self.rng.random(pooled.shape) >= self.dropout).astype(self.dtype) / (1 - self.dropout)
        else:
            keep = np.ones_like(pooled)
        dropped = pooled * keep
        logits = dropped @ self.Wo + self.bo
        self.cache = (ids, ids_rev, mask, hcat.shape, arg, keep, dropped)
        return logits

    def predict_proba(self, ids, batch_size=512):
        out = [sigmoid(self.forward(ids[s:s + batch_size])) for s in range(0, len(ids), batch_size)]
        return np.concatenate(out)

    # ---------- loss + backward ----------
    def loss_and_backward(self, logits, Y):
        B = len(Y)
        p = sigmoid(logits)
        eps = 1e-7
        loss = -np.mean(np.sum(Y * np.log(p + eps) + (1 - Y) * np.log(1 - p + eps), axis=1))
        dlogits = (p - Y) / B                                    # d(BCE)/d(logit)

        ids, ids_rev, mask, shape, arg, keep, dropped = self.cache
        self.dWo = dropped.T @ dlogits
        self.dbo = dlogits.sum(0)
        dpooled = (dlogits @ self.Wo.T) * keep
        dhcat = np.zeros(shape, self.dtype)                      # route grad to the max position
        b_idx, h_idx = np.meshgrid(np.arange(shape[0]), np.arange(shape[2]), indexing="ij")
        dhcat[b_idx, arg, h_idx] = dpooled
        H = shape[2] // 2
        dxf = self.fwd.backward(dhcat[:, :, :H])
        dxb = self.bwd.backward(dhcat[:, :, H:])
        self.dE = np.zeros_like(self.E)
        np.add.at(self.dE, ids, dxf)
        np.add.at(self.dE, ids_rev, dxb)
        self.dE[0] = 0.0
        return loss


class Adam:
    def __init__(self, params, lr=2e-3, beta1=0.9, beta2=0.999, eps=1e-8, clip=5.0):
        self.lr, self.b1, self.b2, self.eps, self.clip = lr, beta1, beta2, eps, clip
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
        scale = min(1.0, self.clip / (norm + 1e-12))             # gradient clipping
        for k in params:
            g = grads[k] * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)
        return norm


def gradient_check(seed=0):
    """Compare analytic and numerical gradients on a tiny float64 model."""
    rng = np.random.default_rng(seed)
    model = BiLSTMClassifier(vocab_size=12, n_labels=4, emb_dim=5, hidden=3,
                             dropout=0.0, seed=seed, dtype=np.float64)
    ids = np.array([[3, 5, 7, 0, 0], [2, 9, 4, 11, 6], [8, 1, 0, 0, 0]])
    Y = rng.integers(0, 2, (3, 4)).astype(np.float64)
    model.loss_and_backward(model.forward(ids), Y)
    grads = {k: v.copy() for k, v in model.grads().items()}
    worst = 0.0
    for name, P in model.params().items():
        for _ in range(6):
            idx = tuple(rng.integers(0, s) for s in P.shape)
            if name == "E" and idx[0] == 0:
                continue
            old = P[idx]
            P[idx] = old + 1e-5
            lp = model.loss_and_backward(model.forward(ids), Y)
            P[idx] = old - 1e-5
            lm = model.loss_and_backward(model.forward(ids), Y)
            P[idx] = old
            num = (lp - lm) / 2e-5
            rel = abs(num - grads[name][idx]) / max(1e-8, abs(num) + abs(grads[name][idx]))
            worst = max(worst, rel)
    return worst


if __name__ == "__main__":
    print(f"max relative gradient error: {gradient_check():.2e}  (should be < 1e-5)")
