import json
import re
import sys
from pathlib import Path

import numpy as np

from model_v3 import SentimentCNN, MAX_LENGTH, NAMES

ROOT = Path(__file__).resolve().parent
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

with (ROOT / "vocab_v3.json").open(encoding="utf-8") as f:
    vocab = json.load(f)

model = SentimentCNN(vocab_size=len(vocab), seed=42)
model.load(ROOT / "best_model_v3.npz")


def predict(text):
    tokens = TOKEN_PATTERN.findall(text.lower())[:MAX_LENGTH]
    token_ids = [vocab.get(t, 1) for t in tokens] or [1]

    ids = np.zeros((1, MAX_LENGTH), dtype=np.int32)
    ids[0, :len(token_ids)] = token_ids

    probs, _ = model.forward(ids)
    scores = probs[0]
    index = int(np.argmax(scores))

    return {
        "sentiment": NAMES[index],
        "confidence": float(scores[index]),
        "negative": float(scores[0]),
        "positive": float(scores[1]),
    }


def display(text):
    result = predict(text)
    print("\n=== VALLERI SENTIMENT ENGINE V3 ===")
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
