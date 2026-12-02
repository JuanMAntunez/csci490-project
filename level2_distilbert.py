"""Task A, Level 2: DistilBERT (pretrained on English Wikipedia + BookCorpus), fine-tuned to predict the venue.

    python level2_distilbert.py                 # tune lr on validation (seed 0), then seeds 0, 1, 2
    python level2_distilbert.py --lr 2e-5       # skip tuning, use this lr for seeds 0, 1, 2
    python level2_distilbert.py --lr 2e-5 --seeds 1 2   # only some seeds (if Colab disconnects)

Run on a GPU (Colab T4): about 4 minutes per run, about 20 minutes for the whole script.

Part 1 tunes the learning rate on the VALIDATION set only (seed 0, no test data).
Part 2 trains the chosen setting with seeds 0, 1, 2 and evaluates the test set once per seed.
The model: the [CLS] vector of the last DistilBERT layer -> one linear layer -> 6 venue logits.
All weights (DistilBERT and the new layer) are trained, with AdamW and a linear warmup/decay schedule.
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from mustcite import RESULTS, VENUES, evaluate_a, load_task_a, save_results

NAME = "distilbert-base-uncased"
MAX_LEN = 256        # tokens per abstract (title + abstract), same cut as Level 1
EPOCHS = 3           # the best of the 3 epochs is chosen on validation
BATCH = 32
WARMUP = 0.1         # first 10% of the steps: learning rate rises from 0
LRS = (2e-5, 5e-5)   # tried on validation in Part 1
device = "cuda" if torch.cuda.is_available() else "cpu"

train, val, test = load_task_a()
tok = AutoTokenizer.from_pretrained(NAME)


def text(df):
    return (df.title + ". " + df.abstract).tolist()


class VenueClassifier(nn.Module):
    def __init__(self, n_classes=6):
        super().__init__()
        self.enc = AutoModel.from_pretrained(NAME)                       # 66M pretrained parameters
        self.head = nn.Linear(self.enc.config.hidden_size, n_classes)    # 768 -> 6, new

    def forward(self, batch):
        h = self.enc(**batch).last_hidden_state[:, 0]                    # [CLS] vector, (B, 768)
        return self.head(h)                                              # (B, 6) logits


def batches(texts, idx):
    """Yield tokenized batches (padded to the longest text in the batch) for the rows in idx."""
    for i in range(0, len(idx), BATCH):
        rows = idx[i:i + BATCH]
        b = tok([texts[j] for j in rows], truncation=True, max_length=MAX_LEN,
                padding=True, return_tensors="pt")
        yield {k: v.to(device) for k, v in b.items()}, rows


def logits_for(model, texts):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        for b, _ in batches(texts, list(range(len(texts)))):
            out.append(model(b).float().cpu())
    return torch.cat(out)


def run(seed, lr, final=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = VenueClassifier(len(VENUES)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")   # mixed precision: faster on a T4
    lossf = nn.CrossEntropyLoss()
    Xtr, ytr = text(train), torch.tensor(train.label.values)
    Xva, yva = text(val), torch.tensor(val.label.values)

    best_acc, best_state, best_epoch, history = -1.0, None, 0, []
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr)).tolist()
        total = 0.0
        for b, rows in batches(Xtr, perm):
            y = ytr[rows].to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = lossf(model(b).float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(rows)
        val_logits = logits_for(model, Xva)
        val_loss = lossf(val_logits, yva).item()
        val_acc = (val_logits.argmax(1) == yva).float().mean().item()
        history.append({"epoch": epoch, "train_loss": total / len(Xtr), "val_loss": val_loss, "val_acc": val_acc})
        print(f"  seed {seed} lr {lr} epoch {epoch}: train loss {total / len(Xtr):.3f}  "
              f"val loss {val_loss:.3f}  val acc {val_acc:.4f}  ({time.time() - start:.0f}s)")
        if val_acc > best_acc:           # keep the best epoch, chosen on validation
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_minutes = (time.time() - start) / 60
    model.load_state_dict(best_state)

    if final:                            # the test set is touched ONLY here
        config = {"model": NAME + " + linear head on [CLS]", "lr": lr, "seed": seed, "epochs_max": EPOCHS,
                  "best_epoch": best_epoch, "params": n_params, "max_len": MAX_LEN, "batch": BATCH,
                  "weight_decay": 0.01, "warmup": WARMUP, "fp16": device == "cuda",
                  "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                  "train_minutes": round(train_minutes, 1), "history": history}
        for split, df in (("val", val), ("test", test)):
            pred = logits_for(model, text(df)).argmax(1).tolist()
            config_split = dict(config, predictions=pred)       # kept for the error analysis
            save_results(f"level2_distilbert_seed{seed}_{split}", evaluate_a(df.label, pred), config_split)
    return best_acc, best_epoch, train_minutes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, help="skip tuning and use this learning rate")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    print(f"device: {device}, train {len(train)}, val {len(val)}, test {len(test)}")

    if args.lr is None:
        # PART 1: tune the learning rate on validation only, seed 0
        tuning = []
        for lr in LRS:
            acc, ep, minutes = run(0, lr)
            tuning.append({"lr": lr, "val_accuracy": acc, "best_epoch": ep, "train_minutes": round(minutes, 1)})
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "level2_distilbert_tuning.json").write_text(json.dumps(tuning, indent=2))
        lr = max(tuning, key=lambda r: r["val_accuracy"])["lr"]
        print("tuning:", tuning, "-> chosen lr", lr)
    else:
        lr = args.lr

    # PART 2: final setting, seeds 0, 1, 2 (test evaluated once per seed)
    for seed in args.seeds:
        run(seed, lr, final=True)
