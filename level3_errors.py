"""Level 3, a look at the errors: which NeurIPS / ICLR VALIDATION papers does DistilBERT get wrong
with every seed?  Reads the saved predictions; no training and no test data.

    python level3_errors.py      ->  results/level3_errors_val.json

Uses the title + abstract runs (level3_distilbert_title_abstract_seed{0,1,2}_val.json). The
predictions in those files are in the order of the NeurIPS+ICLR validation rows of load_task_a().
"""
import json

from mustcite import RESULTS, load_task_a

PAIR = ["iclr", "neurips"]
_, val, _ = load_task_a()
val = val[val.venue.isin(PAIR)].reset_index(drop=True)
preds = [json.loads((RESULTS / f"level3_distilbert_title_abstract_seed{s}_val.json").read_text())
         ["config"]["predictions"] for s in (0, 1, 2)]
assert all(len(p) == len(val) for p in preds)

wrong_all = [i for i in range(len(val)) if all(p[i] != val.venue[i] for p in preds)]
right_all = [i for i in range(len(val)) if all(p[i] == val.venue[i] for p in preds)]
out = {"n_papers": len(val),
       "wrong_with_all_3_seeds": len(wrong_all),
       "right_with_all_3_seeds": len(right_all),
       "seeds_disagree": len(val) - len(wrong_all) - len(right_all)}
for true in PAIR:
    rows = [i for i in wrong_all if val.venue[i] == true]
    out[f"{true}_wrong_with_all_3_seeds"] = len(rows)
    # the first five by paper_id, so the list does not depend on the row order
    ex = val.loc[rows].sort_values("paper_id").head(5)
    out[f"examples_true_{true}"] = [{"paper_id": str(r.paper_id), "title": r.title} for r in ex.itertuples()]

(RESULTS / "level3_errors_val.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
