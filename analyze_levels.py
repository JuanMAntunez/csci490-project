"""Read every results file and print the tables for the README and the slides; draw the figures.

    python analyze_levels.py

Works before Level 2 / Level 3 DistilBERT have run: missing files are reported and skipped.
Per-venue recall uses VALIDATION (the test set is only reported, never analyzed for choices).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mustcite import RESULTS, ROOT, VENUES

FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
COLORS = {"Level 0": "#257de0", "Level 1": "#f47230", "Level 2": "#00b894"}   # fixed per level
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def seeds(prefix, split):
    runs = [load(f"{prefix}_seed{s}_{split}") for s in (0, 1, 2)]
    return runs if all(runs) else None


def pct(xs):
    return f"{100 * np.mean(xs):.1f} ± {100 * np.std(xs):.1f}"


def recall(cm):
    cm = np.asarray(cm, dtype=float)
    return 100 * np.diag(cm) / cm.sum(1).clip(min=1)


# ---- Main results table, Levels 0-2 -------------------------------------------------------------
levels = {"Level 0": ("TF-IDF + logistic regression", "level0_task_a", False),
          "Level 1": ("Embedding bag, d = 64", "level1_bag", True),
          "Level 2": ("DistilBERT, fine-tuned", "level2_distilbert", True)}
val_cms = {}
print("| Level | Model | Val acc | Val macro-F1 | Test acc | Test macro-F1 |")
print("|---|---|---|---|---|---|")
for lvl, (model, prefix, has_seeds) in levels.items():
    if has_seeds:
        v, t = seeds(prefix, "val"), seeds(prefix, "test")
        if not (v and t):
            print(f"| {lvl} | {model} | not run yet ({prefix}_seed*_*.json missing) | | | |")
            continue
        row = [pct([r["metrics"][k] for r in rs]) for rs in (v, t) for k in ("accuracy", "macro_f1")]
        val_cms[lvl] = np.mean([r["metrics"]["confusion_matrix"] for r in v], axis=0)
    else:
        v, t = load(f"{prefix}_val"), load(f"{prefix}_test")
        row = [f"{100 * r['metrics'][k]:.1f}" for r in (v, t) for k in ("accuracy", "macro_f1")]
        val_cms[lvl] = np.array(v["metrics"]["confusion_matrix"])
    print(f"| {lvl} | {model} | {row[0]} | {row[1]} | {row[2]} | {row[3]} |")
print("Accuracy and macro-F1 in %, mean ± sd (population) over seeds 0, 1, 2. Chance: 16.7%.")

tuning = load("level2_distilbert_tuning")
if tuning:
    print("\nLevel 2 tuning (seed 0, validation):", tuning)
v2 = seeds("level2_distilbert", "val")
if v2:
    c = v2[0]["config"]
    print(f"Level 2: lr {c['lr']}, best epochs {[r['config']['best_epoch'] for r in v2]}, "
          f"train minutes {[r['config']['train_minutes'] for r in v2]} on {c['gpu']}, params {c['params']:,}")

# ---- Per-venue recall on validation -------------------------------------------------------------
print("\nPer-venue recall on validation (%), mean of seeds:")
print("| Venue | " + " | ".join(val_cms) + " |")
print("|---|" + "---|" * len(val_cms))
recalls = {lvl: recall(cm) for lvl, cm in val_cms.items()}
for i, v in enumerate(VENUES):
    print(f"| {v.upper()} | " + " | ".join(f"{recalls[l][i]:.1f}" for l in val_cms) + " |")

fig, ax = plt.subplots(figsize=(8, 3.8))
w = 0.8 / len(recalls)
for k, (lvl, r) in enumerate(recalls.items()):
    ax.bar(np.arange(6) + (k - (len(recalls) - 1) / 2) * w, r, w * 0.9, label=lvl, color=COLORS[lvl])
ax.axhline(100 / 6, color=INK2, ls="--", lw=1)
ax.text(5.55, 100 / 6 + 1.5, "chance", color=INK2, fontsize=9, ha="right")
ax.set_xticks(range(6), [v.upper() if v != "neurips" else "NeurIPS" for v in VENUES])
ax.set_ylabel("validation recall (%)"); ax.set_ylim(0, 100)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=len(recalls), loc="upper left")
fig.savefig(FIGURES / "per_venue_recall.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- Confusion matrix of the best level available ----------------------------------------------
best = "Level 2" if "Level 2" in val_cms else "Level 1"
cm = val_cms[best]
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap="Blues")
names = [v.upper() if v != "neurips" else "NeurIPS" for v in VENUES]
ax.set_xticks(range(6), names, rotation=45, ha="right"); ax.set_yticks(range(6), names)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > cm.max() * 0.55 else INK)
ax.set_xlabel("predicted venue"); ax.set_ylabel("true venue")
ax.spines[:].set_visible(False)
fig.savefig(FIGURES / f"confusion_{best.replace(' ', '').lower()}_val.png", dpi=200, bbox_inches="tight")
plt.close(fig)
off = sorted(((cm[i, j], VENUES[i], VENUES[j]) for i in range(6) for j in range(6) if i != j), reverse=True)
print(f"\n{best} largest confusions on validation (mean count, true -> predicted):",
      [(round(float(n)), a, b) for n, a, b in off[:4]])

# ---- Level 2 loss curve, seed 0 -----------------------------------------------------------------
if v2:
    h = v2[0]["config"]["history"]
    ep = [x["epoch"] for x in h]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(ep, [x["train_loss"] for x in h], marker="o", lw=2, color="#257de0", label="train loss")
    ax.plot(ep, [x["val_loss"] for x in h], marker="o", lw=2, color="#f47230", label="validation loss")
    ax.axvline(v2[0]["config"]["best_epoch"], ls="--", color=INK2, lw=1, label="best epoch")
    ax.set_xticks(ep); ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
    ax.yaxis.grid(True, color=GRID); ax.legend(frameon=False)
    fig.savefig(FIGURES / "level2_distilbert_loss.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- Level 3: NeurIPS vs ICLR --------------------------------------------------------------------
print("\nLevel 3, NeurIPS vs ICLR (chance 50%): accuracy %")
print("| Model | Input | Validation | Test |")
print("|---|---|---|---|")
l3 = {}
for inp, label in (("title", "title only"), ("title_abstract", "title + abstract")):
    v, t = load(f"level3_tfidf_{inp}_val"), load(f"level3_tfidf_{inp}_test")
    if v and t:
        l3[("TF-IDF + LR", label)] = ([v["metrics"]["accuracy"]], [t["metrics"]["accuracy"]])
        print(f"| TF-IDF + LR (C={v['config']['C']}) | {label} | {100 * v['metrics']['accuracy']:.1f} "
              f"| {100 * t['metrics']['accuracy']:.1f} |")
for inp, label in (("title", "title only"), ("title_abstract", "title + abstract")):
    v, t = seeds(f"level3_distilbert_{inp}", "val"), seeds(f"level3_distilbert_{inp}", "test")
    if v and t:
        l3[("DistilBERT", label)] = ([r["metrics"]["accuracy"] for r in v], [r["metrics"]["accuracy"] for r in t])
        print(f"| DistilBERT | {label} | {pct(l3[('DistilBERT', label)][0])} | {pct(l3[('DistilBERT', label)][1])} |")
    else:
        print(f"| DistilBERT | {label} | not run yet | |")
ref = load("level3_tfidf_reference_acl_cvpr_val")
if ref:
    print(f"Reference pair ACL vs CVPR, TF-IDF + LR, validation: {100 * ref['metrics']['accuracy']:.1f}")
for inp in ("title", "title_abstract"):
    t = load(f"level3_tfidf_{inp}_test")
    if t:
        cm3 = t["metrics"]["confusion_matrix"]
        print(f"TF-IDF {inp} test: predicted NeurIPS for {cm3[3][5] + cm3[5][5]} of 1000 papers")

if l3:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    keys = list(l3)
    x = np.arange(len(keys))
    for k, (split, color) in enumerate((("validation", "#257de0"), ("test", "#f47230"))):
        means = [100 * np.mean(l3[key][k]) for key in keys]
        sds = [100 * np.std(l3[key][k]) for key in keys]
        sds = [sd if len(l3[key][k]) > 1 else 0 for sd, key in zip(sds, keys)]   # one TF-IDF run: no bar
        ax.bar(x + (k - 0.5) * 0.38, means, 0.34, yerr=sds, capsize=3 if any(sds) else 0,
               color=color, label=split)
    ax.axhline(50, color=INK2, ls="--", lw=1); ax.text(-0.45, 51, "chance 50%", color=INK2, fontsize=9)
    if ref:
        ax.axhline(100 * ref["metrics"]["accuracy"], color="#00b894", ls=":", lw=1.5)
        ax.text(-0.45, 100 * ref["metrics"]["accuracy"] + 1.5, "ACL vs CVPR, same recipe (val)",
                color=INK2, fontsize=9)
    ax.set_xticks(x, [f"{m}\n{i}" for m, i in keys]); ax.set_ylim(40, 100)
    ax.set_ylabel("accuracy (%)"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.88))
    fig.savefig(FIGURES / "level3_neurips_iclr.png", dpi=200, bbox_inches="tight"); plt.close(fig)

words = load("level3_tfidf_top_words")
if words:
    for side in ("neurips", "iclr"):
        print(f"Top {side} words (title + abstract):", ", ".join(w for w, _ in words["title_abstract"][side][:12]))
print("\nFigures written to", FIGURES.relative_to(ROOT))
