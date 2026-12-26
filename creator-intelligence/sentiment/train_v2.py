import json
from pathlib import Path
import numpy as np
from model_v2 import SentimentModelV2

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "encoded"

EPOCHS = 8
BATCH_SIZE = 128
LEARNING_RATE = 0.1

BEST = ROOT / "best_model_v2.npz"
LATEST = ROOT / "latest_model_v2.npz"
STATE = ROOT / "training_state.json"


def load_split(split):
    X = np.load(DATA / f"{split}_x.npy", mmap_mode="r")
    y = np.load(DATA / f"{split}_y.npy", mmap_mode="r")
    return X, y


def metrics(cm):
    f1s = []

    for c in range(2):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)

    return float(np.trace(cm) / cm.sum()), float(np.mean(f1s))


def evaluate(model, X, y):
    cm = np.zeros((2, 2), dtype=np.int64)

    for start in range(0, len(y), BATCH_SIZE):
        end = start + BATCH_SIZE
        ids = np.asarray(X[start:end], dtype=np.int32)
        labels = np.asarray(y[start:end], dtype=np.int32)

        _, _, probs, _, _ = model.forward(ids)
        predicted = probs.argmax(axis=1)
        np.add.at(cm, (labels, predicted), 1)

    return cm


def main():
    with (ROOT / "vocab_v2.json").open(encoding="utf-8") as f:
        vocab = json.load(f)

    X, y = load_split("train")
    X_val, y_val = load_split("validation")

    model = SentimentModelV2(len(vocab))
    best_f1 = -1.0
    start_epoch = 1

    if STATE.exists() and LATEST.exists():
        state = json.loads(STATE.read_text())
        model.load(LATEST)
        best_f1 = state["best_f1"]
        start_epoch = state["epoch"] + 1
        print("Resuming from epoch", start_epoch)

    print("Training examples:", len(y))
    print("Validation examples:", len(y_val))
    print("Vocabulary size:", len(vocab))
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE, flush=True)

    for epoch in range(start_epoch, EPOCHS + 1):
        rng = np.random.default_rng(42 + epoch)
        order = rng.permutation(len(y))
        total_loss = 0.0
        total_batches = (len(y) + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_num, start in enumerate(
            range(0, len(y), BATCH_SIZE), 1
        ):
            idx = order[start:start + BATCH_SIZE]
            ids = np.asarray(X[idx], dtype=np.int32)
            labels = np.asarray(y[idx], dtype=np.int32)

            loss = model.train_batch(ids, labels, LEARNING_RATE)
            total_loss += loss * len(idx)

            if batch_num % 500 == 0:
                print(
                    f"Epoch {epoch}/{EPOCHS} | "
                    f"Batch {batch_num}/{total_batches} | "
                    f"Loss {total_loss / (start + len(idx)):.4f}",
                    flush=True
                )

        cm = evaluate(model, X_val, y_val)
        acc, macro_f1 = metrics(cm)

        print(
            f"\nEpoch {epoch}/{EPOCHS} complete"
            f"\nTraining loss: {total_loss / len(y):.4f}"
            f"\nValidation accuracy: {acc:.2%}"
            f"\nValidation macro F1: {macro_f1:.4f}",
            flush=True
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            model.save(BEST)
            print("Best V2 model saved.", flush=True)

        model.save(LATEST)
        STATE.write_text(json.dumps({
            "epoch": epoch,
            "best_f1": best_f1
        }))

        print("Checkpoint saved.\n", flush=True)

    print(f"Training complete. Best macro F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
