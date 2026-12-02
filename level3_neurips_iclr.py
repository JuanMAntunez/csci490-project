"""Level 3: can a fine-tuned DistilBERT tell NeurIPS papers from ICLR papers, and does the abstract help?

    python level3_neurips_iclr.py                  # both inputs, seeds 0, 1, 2 (about 10 minutes on a T4)
    python level3_neurips_iclr.py --input title    # one input only

Controlled comparison: the two settings differ ONLY in the input text.
    title           the title alone
    title_abstract  title + ". " + abstract (the Level 2 input)
Everything else is fixed to the Level 2 recipe (lr 2e-5, 3 epochs, best epoch on validation, max length 256).
Data: only the NeurIPS and ICLR papers of each split (train 4,000, validation 1,000, test 1,000).
Chance is 50%. The test set is evaluated once per seed and input, after the setting is fixed.
"""
import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from mustcite import evaluate_a, load_task_a, save_results

NAME = "distilbert-base-uncased"
PAIR = ["iclr", "neurips"]   # binary label: 0 = ICLR, 1 = NeurIPS
LR = 2e-5                    # fixed in advance (the Level 2 recipe), not tuned on this task
MAX_LEN, EPOCHS, BATCH, WARMUP = 256, 3, 32, 0.1
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(NAME)
train, val, test = (df[df.venue.isin(PAIR)].reset_index(drop=True) for df in load_task_a())


def text(df, inp):
    return (df.title if inp == "title" else df.title + ". " + df.abstract).tolist()


def labels(df):
    return torch.tensor(df.venue.map(PAIR.index).values)


class PairClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(NAME)
        self.head = nn.Linear(self.enc.config.hidden_size, 2)

    def forward(self, batch):
        return self.head(self.enc(**batch).last_hidden_state[:, 0])


def batches(texts, idx):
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


def run(seed, inp):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = PairClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    lossf = nn.CrossEntropyLoss()
    Xtr, ytr, Xva, yva = text(train, inp), labels(train), text(val, inp), labels(val)

    best_acc, best_state, best_epoch, history = -1.0, None, 0, []
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for b, rows in batches(Xtr, torch.randperm(len(Xtr)).tolist()):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = lossf(model(b).float(), ytr[rows].to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        val_acc = (logits_for(model, Xva).argmax(1) == yva).float().mean().item()
        history.append({"epoch": epoch, "val_acc": val_acc})
        print(f"  {inp} seed {seed} epoch {epoch}: val acc {val_acc:.4f} ({time.time() - start:.0f}s)")
        if val_acc > best_acc:           # best epoch chosen on validation
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    config = {"model": NAME + " + linear head on [CLS]", "task": "neurips vs iclr", "input": inp,
              "lr": LR, "seed": seed, "epochs_max": EPOCHS, "best_epoch": best_epoch, "max_len": MAX_LEN,
              "batch": BATCH, "train_size": len(train), "train_minutes": round((time.time() - start) / 60, 1),
              "history": history}
    for split, df in (("val", val), ("test", test)):   # test touched once per seed and input
        pred = [PAIR[i] for i in logits_for(model, text(df, inp)).argmax(1).tolist()]
        # evaluate_a takes venue names; only the iclr and neurips rows of its matrix are used
        save_results(f"level3_distilbert_{inp}_seed{seed}_{split}", evaluate_a(df.venue, pred),
                     dict(config, predictions=pred))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=["title", "title_abstract"], nargs="+",
                    default=["title", "title_abstract"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    print(f"device: {device}, train {len(train)}, val {len(val)}, test {len(test)} (NeurIPS + ICLR only)")
    for inp in args.input:
        for seed in args.seeds:
            run(seed, inp)
