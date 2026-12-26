import re
import numpy as np

NAMES = ["Negative", "Positive"]

MAX_LENGTH = 64
EMBEDDING_DIM = 64
HIDDEN_DIM = 128

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text):
    return TOKEN_PATTERN.findall(text.lower())


def encode(text, vocab):
    tokens = tokenize(text)[:MAX_LENGTH]
    ids = [vocab.get(t, 1) for t in tokens]
    return ids or [1]


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(x)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class SentimentModelV2:
    def __init__(self, vocab_size, seed=42):
        rng = np.random.default_rng(seed)

        self.E = rng.normal(
            0, 0.1,
            (vocab_size, EMBEDDING_DIM)
        ).astype(np.float32)

        self.E[0] = 0

        self.W1 = rng.normal(
            0, np.sqrt(2 / EMBEDDING_DIM),
            (EMBEDDING_DIM, HIDDEN_DIM)
        ).astype(np.float32)

        self.b1 = np.zeros(
            HIDDEN_DIM, dtype=np.float32
        )

        self.W2 = rng.normal(
            0, np.sqrt(1 / HIDDEN_DIM),
            (HIDDEN_DIM, 2)
        ).astype(np.float32)

        self.b2 = np.zeros(2, dtype=np.float32)

    def forward(self, ids):
        mask = (ids != 0).astype(np.float32)

        lengths = np.maximum(
            mask.sum(axis=1, keepdims=True), 1
        )

        pooled = (
            self.E[ids] * mask[:, :, None]
        ).sum(axis=1) / lengths

        hidden = np.maximum(
            pooled @ self.W1 + self.b1, 0
        )

        probs = softmax(hidden @ self.W2 + self.b2)

        return pooled, hidden, probs, mask, lengths

    def train_batch(self, ids, labels, lr):
        pooled, hidden, probs, mask, lengths = (
            self.forward(ids)
        )

        batch_size = len(labels)

        loss = -np.log(
            np.maximum(
                probs[np.arange(batch_size), labels],
                1e-12
            )
        ).mean()

        # Softmax + cross-entropy gradient
        d_output = probs.copy()
        d_output[np.arange(batch_size), labels] -= 1
        d_output /= batch_size

        dW2 = hidden.T @ d_output
        db2 = d_output.sum(axis=0)

        d_hidden = d_output @ self.W2.T
        d_hidden *= (hidden > 0)

        dW1 = pooled.T @ d_hidden
        db1 = d_hidden.sum(axis=0)

        d_pooled = d_hidden @ self.W1.T

        # Distribute pooled gradients across tokens
        d_embed = (
            d_pooled[:, None, :]
            / lengths[:, :, None]
        )

        d_embed = d_embed * mask[:, :, None]

        # Accumulate gradients for repeated token IDs
        np.add.at(
            self.E,
            ids,
            -lr * d_embed
        )

        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

        return float(loss)

    def save(self, path):
        np.savez(
            path,
            E=self.E,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2
        )

    def load(self, path):
        with np.load(path) as weights:
            for name in ["E", "W1", "b1", "W2", "b2"]:
                setattr(self, name, weights[name].copy())
