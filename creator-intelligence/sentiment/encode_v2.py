import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np

from model_v2 import tokenize, encode, MAX_LENGTH

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "prepared_v2"
OUT = ROOT / "encoded"
OUT.mkdir(exist_ok=True)

VOCAB_LIMIT = 20000
SPLITS = ["train", "validation", "test"]
LABELS = {"negative": 0, "positive": 1}

print("Building vocabulary from training data only...")

counter = Counter()
sizes = {}

for split in SPLITS:
    count = 0

    with (SOURCE / f"{split}.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            count += 1

            if split == "train":
                counter.update(
                    tokenize(row["text"])[:MAX_LENGTH]
                )

    sizes[split] = count
    print(f"{split}: {count:,} rows", flush=True)

vocab = {"<PAD>": 0, "<UNK>": 1}

for token, _ in counter.most_common(VOCAB_LIMIT - 2):
    if token not in vocab:
        vocab[token] = len(vocab)

del counter

with (ROOT / "vocab_v2.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(vocab, f, ensure_ascii=False)

print("Vocabulary size:", len(vocab))

for split in SPLITS:
    n = sizes[split]

    X = np.lib.format.open_memmap(
        OUT / f"{split}_x.npy",
        mode="w+",
        dtype=np.uint16,
        shape=(n, MAX_LENGTH)
    )

    y = np.lib.format.open_memmap(
        OUT / f"{split}_y.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n,)
    )

    X[:] = 0

    with (SOURCE / f"{split}.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for i, row in enumerate(csv.DictReader(f)):
            ids = encode(row["text"], vocab)

            X[i, :len(ids)] = ids
            y[i] = LABELS[row["label"].strip().lower()]

            if (i + 1) % 100000 == 0:
                print(
                    f"{split}: {i+1:,}/{n:,}",
                    flush=True
                )

    X.flush()
    y.flush()
    del X, y

    print(f"{split}: encoding complete", flush=True)

print("\nV2 encoding complete.")
