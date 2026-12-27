import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MAX_LENGTH = 64
EMBED_DIM = 64
FILTERS = 32
KERNELS = (2, 3, 4)
HIDDEN_DIM = 64

NAMES = ["Negative", "Positive"]


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


class SentimentCNN:
    def __init__(self, vocab_size, seed=42):
        rng = np.random.default_rng(seed)

        def weight(shape, scale):
            return rng.normal(
                0, scale, shape
            ).astype(np.float32)

        self.p = {}

        self.p["E"] = weight(
            (vocab_size, EMBED_DIM), 0.1
        )
        self.p["E"][0] = 0

        for k in KERNELS:
            self.p[f"C{k}"] = weight(
                (k * EMBED_DIM, FILTERS),
                np.sqrt(2 / (k * EMBED_DIM))
            )
            self.p[f"conv_b{k}"] = np.zeros(
                FILTERS, dtype=np.float32
            )

        self.p["W1"] = weight(
            (FILTERS * len(KERNELS), HIDDEN_DIM),
            np.sqrt(2 / (FILTERS * len(KERNELS)))
        )
        self.p["b1"] = np.zeros(
            HIDDEN_DIM, dtype=np.float32
        )

        self.p["W2"] = weight(
            (HIDDEN_DIM, 2),
            np.sqrt(1 / HIDDEN_DIM)
        )
        self.p["b2"] = np.zeros(2, dtype=np.float32)

        self.m = {
            n: np.zeros_like(v) for n, v in self.p.items()
        }
        self.v = {
            n: np.zeros_like(v) for n, v in self.p.items()
        }
        self.step = 0

    def forward(self, ids):
        ids = np.asarray(ids, dtype=np.int32)
        batch, length = ids.shape
        lengths = np.maximum((ids != 0).sum(axis=1), 1)

        embeddings = self.p["E"][ids]
        pooled_parts = []
        cache = []

        for k in KERNELS:
            windows = sliding_window_view(
                embeddings, k, axis=1
            )

            # (batch, positions, kernel, embedding)
            windows = windows.transpose(0, 1, 3, 2)
            positions = windows.shape[1]

            flat = np.ascontiguousarray(
                windows
            ).reshape(-1, k * EMBED_DIM)

            z = (
                flat @ self.p[f"C{k}"]
                + self.p[f"conv_b{k}"]
            ).reshape(batch, positions, FILTERS)

            a = np.maximum(z, 0)

            # Ignore windows beginning in padding.
            valid = (
                np.arange(positions)[None, :]
                < lengths[:, None]
            )
            a = np.where(valid[:, :, None], a, 0)

            best = a.argmax(axis=1)
            pooled = a.max(axis=1)

            pooled_parts.append(pooled)
            cache.append((k, best, pooled))

        pooled = np.concatenate(pooled_parts, axis=1)

        hidden = np.maximum(
            pooled @ self.p["W1"] + self.p["b1"], 0
        )

        probs = softmax(
            hidden @ self.p["W2"] + self.p["b2"]
        )

        return probs, (ids, cache, pooled, hidden)

    def train_batch(self, ids, labels, lr=0.001):
        labels = np.asarray(labels, dtype=np.int32)
        probs, state = self.forward(ids)
        ids, cache, pooled, hidden = state

        batch = len(labels)
        rows = np.arange(batch)

        loss = -np.log(
            np.maximum(probs[rows, labels], 1e-12)
        ).mean()

        d = probs.copy()
        d[rows, labels] -= 1
        d /= batch

        grads = {}
        grads["W2"] = hidden.T @ d
        grads["b2"] = d.sum(axis=0)

        dh = (d @ self.p["W2"].T) * (hidden > 0)

        grads["W1"] = pooled.T @ dh
        grads["b1"] = dh.sum(axis=0)

        dp = dh @ self.p["W1"].T
        parts = np.split(dp, len(KERNELS), axis=1)

        dE = np.zeros_like(self.p["E"])

        for (k, best, pooled_k), part in zip(cache, parts):
            # Max-pooling and ReLU backward pass.
            dz = part * (pooled_k > 0)

            # Only the winning window per filter
            # receives a gradient.
            offsets = np.arange(k)
            token_pos = best[:, :, None] + offsets

            selected_ids = ids[
                rows[:, None, None], token_pos
            ]

            selected_embeddings = self.p["E"][
                selected_ids
            ]

            grads[f"C{k}"] = np.einsum(
                "bfkd,bf->kdf",
                selected_embeddings,
                dz
            ).reshape(k * EMBED_DIM, FILTERS)

            grads[f"conv_b{k}"] = dz.sum(axis=0)

            d_selected = (
                dz[:, :, None, None]
                * self.p[f"C{k}"].T.reshape(
                    FILTERS, k, EMBED_DIM
                )[None, :, :, :]
            )

            np.add.at(
                dE,
                selected_ids,
                d_selected
            )

        dE[0] = 0
        grads["E"] = dE

        # Adam optimizer
        self.step += 1
        beta1, beta2 = 0.9, 0.999

        for name, g in grads.items():
            self.m[name] *= beta1
            self.m[name] += (1 - beta1) * g

            self.v[name] *= beta2
            self.v[name] += (1 - beta2) * (g * g)

            mhat = self.m[name] / (1 - beta1**self.step)
            vhat = self.v[name] / (1 - beta2**self.step)

            self.p[name] -= (
                lr * mhat / (np.sqrt(vhat) + 1e-8)
            )

        self.p["E"][0] = 0

        return float(loss)

    def save(self, path):
        np.savez(
            path,
            **self.p,
            **{f"m_{k}": v for k, v in self.m.items()},
            **{f"v_{k}": v for k, v in self.v.items()},
            step=np.array(self.step)
        )

    def load(self, path):
        with np.load(path) as data:
            for name in self.p:
                self.p[name] = data[name].copy()
                self.m[name] = data[f"m_{name}"].copy()
                self.v[name] = data[f"v_{name}"].copy()

            self.step = int(data["step"])
