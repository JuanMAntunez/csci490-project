"""Level 3 (CPU part): NeurIPS vs ICLR with TF-IDF + logistic regression, and the words that separate them.

    python level3_tfidf_words.py

Same controlled comparison as level3_neurips_iclr.py: title only vs title + abstract, nothing else changes.
C is chosen on validation for each input; the test set is evaluated once with that C.
Logistic regression with liblinear is deterministic, so one run per input (no seeds to vary).
A reference pair (ACL vs CVPR, validation only) shows what the same recipe gets on an easy pair.
The words with the largest positive / negative weights are the ones the model uses for NeurIPS / ICLR.
"""
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from mustcite import RESULTS, evaluate_a, load_task_a, save_results

PAIR = ["iclr", "neurips"]
CS = (0.5, 1, 2, 5, 10)
train, val, test = (df[df.venue.isin(PAIR)].reset_index(drop=True) for df in load_task_a())


def text(df, inp):
    return df.title if inp == "title" else df.title + ". " + df.abstract


def fit(inp, C):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200_000)
    X = vec.fit_transform(text(train, inp))
    y = (train.venue == "neurips").astype(int)          # 1 = NeurIPS, 0 = ICLR
    return vec, LogisticRegression(C=C, max_iter=2000, solver="liblinear").fit(X, y)


def predict(vec, model, df, inp):
    return [PAIR[i] for i in model.predict(vec.transform(text(df, inp)))]


words = {}
for inp in ("title", "title_abstract"):
    tuning = []
    for C in CS:                                          # choose C on validation only
        vec, model = fit(inp, C)
        acc = np.mean(np.array(predict(vec, model, val, inp)) == val.venue.values)
        tuning.append({"C": C, "val_accuracy": float(acc)})
    C = max(tuning, key=lambda r: r["val_accuracy"])["C"]
    vec, model = fit(inp, C)
    config = {"model": "tfidf words+bigrams, min_df=3 + logistic regression", "task": "neurips vs iclr",
              "input": inp, "C": C, "tuning": tuning, "train_size": len(train)}
    for split, df in (("val", val), ("test", test)):       # test touched once per input
        save_results(f"level3_tfidf_{inp}_{split}", evaluate_a(df.venue, predict(vec, model, df, inp)), config)

    w = model.coef_[0]
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(w)
    words[inp] = {"neurips": [[names[i], round(float(w[i]), 3)] for i in order[::-1][:25]],
                  "iclr": [[names[i], round(float(w[i]), 3)] for i in order[:25]]}
    print(f"\n{inp}: C={C}")
    print("  NeurIPS words:", ", ".join(n for n, _ in words[inp]["neurips"][:15]))
    print("  ICLR words:   ", ", ".join(n for n, _ in words[inp]["iclr"][:15]))

(RESULTS / "level3_tfidf_top_words.json").write_text(json.dumps(words, indent=2))

# Reference point: the same recipe on an easy pair (ACL vs CVPR), to show the method itself can separate venues.
# Validation only: it is context for the question, not a result we tune or report on test.
ref = ["acl", "cvpr"]
rtr, rva, _ = (df[df.venue.isin(ref)].reset_index(drop=True) for df in load_task_a())
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200_000)
model = LogisticRegression(C=5, max_iter=2000, solver="liblinear").fit(
    vec.fit_transform(text(rtr, "title_abstract")), rtr.venue)
pred = model.predict(vec.transform(text(rva, "title_abstract")))
save_results("level3_tfidf_reference_acl_cvpr_val", evaluate_a(rva.venue, pred),
             {"task": "acl vs cvpr (reference pair)", "input": "title_abstract", "C": 5})
