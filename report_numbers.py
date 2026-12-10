"""Collect every number the final report quotes into one file: results/report_numbers.json.

    python report_numbers.py

It only READS the results files written by the level scripts (no training, no test-set choices)
and computes means, standard deviations (population sd, as in analyze_levels.py) and per-class
recall from the saved confusion matrices. Run it after analyze_levels.py.
"""
import json

import numpy as np

from mustcite import RESULTS, VENUES


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def seeds(prefix, split):
    return [load(f"{prefix}_seed{s}_{split}") for s in (0, 1, 2)]


def ms(xs):
    return {"mean": round(100 * float(np.mean(xs)), 1), "sd": round(100 * float(np.std(xs)), 1),
            "per_seed": [round(100 * float(x), 1) for x in xs]}


def recall(cm):
    cm = np.asarray(cm, dtype=float)
    return 100 * np.diag(cm) / cm.sum(1).clip(min=1)


out = {"note": "Accuracy, macro-F1 and recall in %. mean +- population sd over seeds 0, 1, 2."}

# ---- Main table, Levels 0-2 --------------------------------------------------------------------
main = {}
for split in ("val", "test"):
    r = load(f"level0_task_a_{split}")["metrics"]
    main.setdefault("level0", {})[split] = {"accuracy": round(100 * r["accuracy"], 1),
                                            "macro_f1": round(100 * r["macro_f1"], 1)}
    for lvl, prefix in (("level1", "level1_bag"), ("level2", "level2_distilbert")):
        runs = seeds(prefix, split)
        main.setdefault(lvl, {})[split] = {k: ms([x["metrics"][k] for x in runs])
                                           for k in ("accuracy", "macro_f1")}
out["main_table"] = main

# ---- Per-venue recall, validation and test (test is only reported, never used for a choice) ----
per_venue = {}
for split in ("val", "test"):
    cms = {"level0": np.array(load(f"level0_task_a_{split}")["metrics"]["confusion_matrix"])}
    for lvl, prefix in (("level1", "level1_bag"), ("level2", "level2_distilbert")):
        cms[lvl] = np.mean([x["metrics"]["confusion_matrix"] for x in seeds(prefix, split)], axis=0)
    per_venue[split] = {lvl: dict(zip(VENUES, np.round(recall(cm), 1).tolist())) for lvl, cm in cms.items()}
out["per_venue_recall"] = per_venue

# ---- Level 2 training details ------------------------------------------------------------------
c = [x["config"] for x in seeds("level2_distilbert", "val")]
out["level2_config"] = {"lr": c[0]["lr"], "best_epochs": [x["best_epoch"] for x in c],
                        "train_minutes": [x["train_minutes"] for x in c], "gpu": c[0]["gpu"],
                        "params": c[0]["params"], "max_len": c[0]["max_len"], "batch": c[0]["batch"],
                        "tuning": load("level2_distilbert_tuning"),
                        "seed0_history": c[0]["history"]}

# ---- Level 3: NeurIPS vs ICLR ------------------------------------------------------------------
l3 = {}
for inp in ("title", "title_abstract"):
    for split in ("val", "test"):
        t = load(f"level3_tfidf_{inp}_{split}")
        cm = np.array(t["metrics"]["confusion_matrix"])
        l3.setdefault(f"tfidf_{inp}", {})[split] = {
            "accuracy": round(100 * t["metrics"]["accuracy"], 1),
            "macro_f1": round(100 * t["metrics"]["macro_f1"], 1),
            "C": t["config"]["C"],
            "recall_iclr": round(100 * cm[3, 3] / cm[3].sum(), 1),
            "recall_neurips": round(100 * cm[5, 5] / cm[5].sum(), 1),
            "predicted_neurips_of_1000": int(cm[3, 5] + cm[5, 5])}
        runs = seeds(f"level3_distilbert_{inp}", split)
        cms = np.array([x["metrics"]["confusion_matrix"] for x in runs], dtype=float)
        l3.setdefault(f"distilbert_{inp}", {})[split] = {
            "accuracy": ms([x["metrics"]["accuracy"] for x in runs]),
            "macro_f1": ms([x["metrics"]["macro_f1"] for x in runs]),
            "recall_iclr": ms(cms[:, 3, 3] / cms[:, 3].sum(1)),
            "recall_neurips": ms(cms[:, 5, 5] / cms[:, 5].sum(1)),
            "predicted_neurips_of_1000": round(float(np.mean(cms[:, 3, 5] + cms[:, 5, 5])), 1),
            "best_epochs": [x["config"]["best_epoch"] for x in runs],
            "train_minutes": [x["config"]["train_minutes"] for x in runs]}
for model in ("tfidf", "distilbert"):
    a, b = l3[f"{model}_title_abstract"], l3[f"{model}_title"]
    get = (lambda d: d["accuracy"]["mean"]) if model == "distilbert" else (lambda d: d["accuracy"])
    l3[f"{model}_abstract_gain_points"] = {s: round(get(a[s]) - get(b[s]), 1) for s in ("val", "test")}
l3["reference_acl_cvpr_val_accuracy"] = round(100 * load("level3_tfidf_reference_acl_cvpr_val")["metrics"]["accuracy"], 1)
words = load("level3_tfidf_top_words")
l3["top_words_title_abstract"] = {v: [w for w, _ in words["title_abstract"][v][:12]] for v in ("neurips", "iclr")}
out["level3_neurips_iclr"] = l3

(RESULTS / "report_numbers.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
