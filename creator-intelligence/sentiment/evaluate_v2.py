import json
from pathlib import Path
import numpy as np

from model_v2 import SentimentModelV2, NAMES
from train_v2 import load_split, evaluate, ROOT, BEST

with (ROOT / "vocab_v2.json").open(
    encoding="utf-8"
) as f:
    vocab = json.load(f)

model = SentimentModelV2(len(vocab))
model.load(BEST)

X, y = load_split("test")
cm = evaluate(model, X, y)

total = int(cm.sum())
accuracy = np.trace(cm) / total
baseline = cm.sum(axis=1).max() / total

print("\n=== V2 HELD-OUT TEST RESULTS ===")
print("Total comments:", total)
print(f"Accuracy: {accuracy:.2%}")
print(f"Majority baseline: {baseline:.2%}")

f1s = []

print("\n=== PER-CLASS METRICS ===")

for i, name in enumerate(NAMES):
    tp = int(cm[i, i])
    fp = int(cm[:, i].sum() - tp)
    fn = int(cm[i, :].sum() - tp)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    f1s.append(f1)

    print(f"\n{name}:")
    print(f"  Precision: {precision:.2%}")
    print(f"  Recall:    {recall:.2%}")
    print(f"  F1:        {f1:.4f}")
    print(f"  Support:   {cm[i, :].sum()}")

print(f"\nMacro F1: {np.mean(f1s):.4f}")

print("\n=== CONFUSION MATRIX ===")
print("Rows = actual | Columns = predicted")
print(f"{'':12} {'Negative':>10} {'Positive':>10}")

for i, name in enumerate(NAMES):
    print(
        f"{name:12} "
        f"{cm[i, 0]:10d} {cm[i, 1]:10d}"
    )

negative_total = int(cm[0].sum())
missed_negative = int(cm[0, 1])

print("\n=== CRITICAL ERROR ===")
print(
    f"Negative classified as positive: "
    f"{missed_negative}/{negative_total}"
)

if negative_total:
    print(
        f"Negative-to-positive error rate: "
        f"{missed_negative / negative_total:.2%}"
    )
