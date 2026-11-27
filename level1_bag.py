"""Task A, Level 1: an embedding bag (fastText-style) trained from scratch.

    python level1_bag.py

Part 1 tunes d and the learning rate on the VALIDATION set (seed 0, no test data).
Part 2 trains the best setting with seeds 0, 1, 2 and evaluates the test set once per seed.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from mustcite import RESULTS, VENUES, evaluate_a, load_task_a, save_results

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

MAX_LEN = 256      # tokens kept per abstract
MIN_COUNT = 3      # a word needs 3+ training occurrences to get its own id
EPOCHS = 10
BATCH = 64
device = "cpu"     # the bag is tiny: about a second per epoch

train, val, test = load_task_a()


def text(df):
    return df.title + ". " + df.abstract


def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


# Vocabulary comes from TRAIN only. Id 0 = padding, id 1 = unknown word.
counts = Counter(w for t in text(train) for w in tokenize(t))
vocab = {w: i + 2 for i, w in enumerate(w for w, n in counts.items() if n >= MIN_COUNT)}
V = len(vocab) + 2


def encode(df):
    X = np.zeros((len(df), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(text(df)):
        ids = [vocab.get(w, 1) for w in tokenize(t)][:MAX_LEN]
        X[i, :len(ids)] = ids
    return torch.tensor(X)


Xtr, Xva, Xte = encode(train), encode(val), encode(test)
ytr = torch.tensor(train.label.values)
yva = torch.tensor(val.label.values)


class Bag(nn.Module):
    def __init__(self, V, d=64, n_classes=6):
        super().__init__()
        self.emb = nn.Embedding(V, d, padding_idx=0)
        self.out = nn.Linear(d, n_classes)

    def forward(self, x):                                  # x: (B, T)
        e = self.emb(x)                                    # (B, T, d)
        m = (x != 0).unsqueeze(-1).float()                 # (B, T, 1)
        h = (e * m).sum(1) / m.sum(1).clamp(min=1)         # (B, d) masked mean
        return self.out(h)                                 # (B, 6) logits


def logits_for(model, X):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + 512].to(device)).cpu() for i in range(0, len(X), 512)])


def run(seed, d, lr, final=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = Bag(V, d, len(VENUES)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    best_acc, best_state, best_epoch, history = -1.0, None, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = lossf(model(Xtr[idx].to(device)), ytr[idx].to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_logits = logits_for(model, Xva)
        val_loss = lossf(val_logits, yva).item()
        val_acc = (val_logits.argmax(1) == yva).float().mean().item()
        history.append((total / len(perm), val_loss, val_acc))
        if val_acc > best_acc:           # keep the best epoch, chosen on validation
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    if final:                            # the test set is touched ONLY here
        config = {"model": "embedding bag", "d": d, "lr": lr, "seed": seed, "epochs_max": EPOCHS,
                  "best_epoch": best_epoch, "vocab_size": V, "params": n_params,
                  "max_len": MAX_LEN, "batch": BATCH, "weight_decay": 1e-4}
        for split, df, X in (("val", val, Xva), ("test", test, Xte)):
            pred = logits_for(model, X).argmax(1).tolist()
            save_results(f"level1_bag_seed{seed}_{split}", evaluate_a(df.label, pred), config)
        if seed == 0:
            plt.figure(figsize=(6, 4))
            plt.plot(range(1, EPOCHS + 1), [h[0] for h in history], label="train loss")
            plt.plot(range(1, EPOCHS + 1), [h[1] for h in history], label="validation loss")
            plt.axvline(best_epoch, ls="--", c="gray", label=f"best epoch ({best_epoch})")
            plt.xlabel("epoch"); plt.ylabel("cross-entropy loss")
            plt.title(f"Embedding bag, d={d}, lr={lr}, seed 0")
            plt.legend()
            plt.savefig(FIGURES / "level1_bag_loss.png", dpi=150, bbox_inches="tight")
            plt.close()
    return best_acc, best_epoch, n_params


if __name__ == "__main__":
    print(f"vocabulary: {V} ids, train {len(train)}, val {len(val)}, test {len(test)}")

    # PART 1: tune on validation only, seed 0
    tuning = []
    for d in (32, 64, 128):
        for lr in (1e-3, 3e-3, 1e-2):
            acc, ep, n = run(0, d, lr)
            tuning.append({"d": d, "lr": lr, "val_accuracy": acc, "best_epoch": ep, "params": n})
            print(f"d={d:<4} lr={lr:<6} val acc={acc:.4f} best epoch={ep} params={n}")
    best = max(tuning, key=lambda r: r["val_accuracy"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "level1_bag_tuning.json").write_text(json.dumps(tuning, indent=2))
    print("best on validation:", best)

    # PART 2: final setting, seeds 0, 1, 2 (test evaluated once per seed)
    for seed in (0, 1, 2):
        run(seed, best["d"], best["lr"], final=True)
