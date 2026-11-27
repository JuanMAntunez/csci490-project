"""Read the saved result files and print what goes into the README. Uses validation for the per-venue look."""
import json

import numpy as np

from mustcite import RESULTS, VENUES


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())["metrics"]


def pct(xs):
    return f"{100 * np.mean(xs):.1f} ± {100 * np.std(xs):.1f}"


print("Level 0: val", round(100 * load("level0_task_a_val")["accuracy"], 1),
      "test", round(100 * load("level0_task_a_test")["accuracy"], 1))
for split in ("val", "test"):
    m = [load(f"level1_bag_seed{s}_{split}") for s in (0, 1, 2)]
    print(f"Level 1 {split}: accuracy {pct([x['accuracy'] for x in m])}   macro-F1 {pct([x['macro_f1'] for x in m])}")
    print("   per seed accuracy:", [round(100 * x["accuracy"], 1) for x in m])

print("\nPer-venue recall on VALIDATION (%), Level 0 vs Level 1 (mean of 3 seeds)")
cm0 = np.array(load("level0_task_a_val")["confusion_matrix"])
cm1 = np.mean([np.array(load(f"level1_bag_seed{s}_val")["confusion_matrix"]) for s in (0, 1, 2)], axis=0)
for i, v in enumerate(VENUES):
    print(f"  {v:8s} L0 {100 * cm0[i, i] / cm0[i].sum():5.1f}   L1 {100 * cm1[i, i] / cm1[i].sum():5.1f}   (n={int(cm0[i].sum())})")

print("\nLevel 1 validation confusion matrix, seed 0 (rows true, columns predicted):")
cm = np.array(load("level1_bag_seed0_val")["confusion_matrix"])
print("          " + " ".join(f"{v:>8s}" for v in VENUES))
for i, v in enumerate(VENUES):
    print(f"{v:9s} " + " ".join(f"{x:8d}" for x in cm[i]))
off = [(cm[i, j], VENUES[i], VENUES[j]) for i in range(6) for j in range(6) if i != j]
print("\nLargest confusions (count, true -> predicted):", sorted(off, reverse=True)[:3])
