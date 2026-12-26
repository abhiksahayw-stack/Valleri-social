import json
import sys
from pathlib import Path

import numpy as np

from model_v2 import (
    SentimentModelV2,
    encode,
    MAX_LENGTH,
    NAMES
)

ROOT = Path(__file__).resolve().parent

with (ROOT / "vocab_v2.json").open(
    encoding="utf-8"
) as f:
    vocab = json.load(f)

model = SentimentModelV2(len(vocab))
model.load(ROOT / "best_model_v2.npz")


def predict(text):
    tokens = encode(text, vocab)

    ids = np.zeros(
        (1, MAX_LENGTH),
        dtype=np.int32
    )

    ids[0, :len(tokens)] = tokens

    _, _, probs, _, _ = model.forward(ids)

    scores = probs[0]
    index = int(np.argmax(scores))

    return {
        "sentiment": NAMES[index],
        "confidence": float(scores[index]),
        "negative": float(scores[0]),
        "positive": float(scores[1])
    }


def display(text):
    result = predict(text)

    print("\n=== VALLERI SENTIMENT ENGINE ===")
    print(f"Comment: {text}")
    print(f"Sentiment: {result['sentiment']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Positive: {result['positive']:.2%}")
    print(f"Negative: {result['negative']:.2%}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        display(" ".join(sys.argv[1:]))
    else:
        while True:
            try:
                text = input("\nEnter comment (exit to quit): ")
            except (EOFError, KeyboardInterrupt):
                break

            if text.strip().lower() == "exit":
                break

            if text.strip():
                display(text)
