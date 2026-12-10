Task A: Which conference is this paper from?

**Author:** Juan Antunez · CSCI 490-B9 Deep Learning, NIU, Fall 2026

**Final report:** [`report.pdf`](report.pdf) (source: [`report/report.docx`](report/report.docx), built by `report/build_report.js`).

**AI tool use:** I used VS Code with the assistance of Claude to create a sample.md file, Data check.py, write level1_bag.py, analyze_level1.py and helped organized the README.It also helped me write level2_distilbert.py, level3_*.py and analyze_levels.py, and built the slides. For the final report, Claude wrote report_numbers.py and level3_errors.py (they only read files in results/), drafted report.pdf from this README and the results files, and updated this README; I checked every number against results/. Once I ran the code, I wrote the interpretation myself as to what I saw. I did copy some numbers and put them in here from the results to explain better what i looked at and found. 

## 1. Task

What goes into this model is the input and what comes out are the venues such as AAAI, ACL, CVPR, ICLR, ICML, and NeurIPS. One example input that I chose is "What Question Answering can Learn from Trivia Nerds" and the output is ACL. 

## 2. Motivation

The party that would use my topic choice are individuals who are trying to see how and which venue it interests him/her the most. For example some venues are pretty easy to choose since their definition are unique but then there are other venues that their definition might correlate with other venues making the choice of which to attend or which its paper mostly qualifies under a really difficult choice. Its like having a math problem and trying to figure out whether is algebra, calculus, geometry, etc. Another choice is if someone wrote a paper and are trying to see which one of the venues it falls under to best describe it. 

## 3. Data

The data for "Which conference is this paper from?" comes from "MustCite-Mini which comes from the link https://mustcite.com. From my project the data is totaled to be 18,000 papers. It is then classified into 6 different venues (each holding 500 papers per year) such as NeurIPS (Conference on Neural Information Processing Systems), ICML (International Conference on Machine Learning), ICLR (International Conference on Learning Representations), CVPR (Conference on Computer Vision and Pattern Recognition), ACL (Annual Meeting of the Association for Computational Linguistics), AAAI (AAAI Conference on Artificial Intelligence). Then is even further classified into 6 different years between 2020 to 2025. Between those years the split is broken down sucha as: Train from 2020-2023 which has 12,000 papers, Validation from 2024 with 3,000 papers, and finally Test from 2025 with 3,000 papers which happens only once. 

The following shows the data (from MustCite-Mini) per venue and each split. The following table is the output of "data_check.py.  

| Venue | Train | Validation | Test |
|---|---:|---:|---:|
| AAAI | 2,000 | 500 | 500 |
| ACL | 2,000 | 500 | 500 |
| CVPR | 2,000 | 500 | 500 |
| ICLR | 2,000 | 500 | 500 |
| ICML | 2,000 | 500 | 500 |
| NeurIPS | 2,000 | 500 | 500 |

3 examples that I noticed from reading the data from sample.md are the similarities between NeurIPS, ICML, and ICLR and how difficult it is to classify them. Now if that wasn't difficult already AAAI publishes papers on every AI topic which includes all of the venues. Lastly, ACL and CVPR in my view are the most easiest to tell apart from the rest.  

## 4. Method

**Level 0 result** (from `results/level0_task_a_val.json` and `..._test.json`):

| Model | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Level 0: TF-IDF + logistic regression | 0.424 | 0.4111 | 0.3923 | 0.379 |

**Plan for the next levels.** For each, the number you expect:

| Level | Model | Expected accuracy on validation |
|---|---|---:|
| 1 | MLP or LSTM on word embeddings, trained from scratch | 0.45 |
| 2 | DistilBERT, fine-tuned | 0.52 |
| 3 | NeurIPS-vs-ICLR question (below) | – |

**Level 3 question:** Can a model predict the difference between NeurIPS and ICLR and the solution would be with more detailed and precise information to identify both to make one stand out toward a model. 

## 5. Evaluation

I would use multiple metrics because there is no perfect metric. What one is deficient another isn't so having multiple can be a good idea. Therefor for metric I would pick Accuracy (shows the ones who are correct), Macro-F1 (shows how the model does on every venue equally standards), and Confusion Matrix (shows the venues who where identified incorrectly). As for the split i would also do multiple to cover each basis such as evaluating the final model once and don't re-split data that have already been done. Lastly, what counts as success is beating the level 0 baseline. The metrics that fit my data are the ones that will get me to as close as possible to no errors. 

## 6. Plan

| Dates | What I will do |
|---|---|
| 11/28 – 11/30 | Fine-tune DistilBERT (Level 2), 3 seeds, test once per seed |
| 12/1 – 12/3 | Run the NeurIPS-vs-ICLR experiment; prepare the presentation (Levels 0–2) |

## Final results (all levels)

| Level | Model | Val acc | Val macro-F1 | Test acc | Test macro-F1 | Results files |
|---|---|---|---|---|---|---|
| 0 | TF-IDF + logistic regression | 42.4 | 41.1 | 39.2 | 37.9 | `level0_task_a_{val,test}.json` |
| 1 | Embedding bag, d = 64 | 42.3 ± 0.5 | 39.6 ± 0.4 | 38.8 ± 0.2 | 36.1 ± 0.0 | `level1_bag_seed{0,1,2}_{val,test}.json` |
| 2 | DistilBERT, fine-tuned | 48.0 ± 1.0 | 45.6 ± 0.1 | 45.7 ± 1.3 | 43.9 ± 0.3 | `level2_distilbert_seed{0,1,2}_{val,test}.json` |
| 3 | NeurIPS vs ICLR (2 classes, chance 50%), best: DistilBERT, title + abstract | 57.7 ± 0.4 | 57.4 ± 0.3 | 56.6 ± 0.9 | 55.9 ± 0.8 | `level3_distilbert_title_abstract_seed{0,1,2}_{val,test}.json` |

Accuracy and macro-F1 in %, mean ± sd (population) over seeds 0, 1, 2. Six-way chance: 16.7%. Level 3 details are in section 8; the report is [`report.pdf`](report.pdf).

## 7. Progress report (Level 1)
### Results

| Level | Model | Validation | Test | Results files |
|---|---|---|---|---|
| 0 | TF-IDF + logistic regression | 42.4 | 39.2 | `level0_task_a_val.json`, `level0_task_a_test.json` |
| 1 | Embedding bag, d = 64 | 42.3 ± 0.5 | 38.8 ± 0.2 | `level1_bag_seed{0,1,2}_{val,test}.json` |
| 2 | DistilBERT, fine-tuned | 48.0 ± 1.0 | 45.7 ± 1.3 | `level2_distilbert_seed{0,1,2}_{val,test}.json` |

Accuracy in %, mean ± standard deviation (population sd) over seeds 0, 1, 2. Chance is 16.7%.


### 7a. What I built
`level1_bag.py` is an embedding bag: each abstract (title + abstract, lowercased, split into words, cut at 256 tokens) becomes word ids from a 17,323-id vocabulary built from training words seen 3+ times. An `nn.Embedding(17323, 64)` gives one vector per token, a masked mean over non-padding tokens gives one 64-number vector per abstract, and a linear layer gives 6 venue logits. It has 1,109,062 trainable parameters. It is trained with cross-entropy and AdamW (weight decay 1e-4, batch 64) for up to 10 epochs, keeping the epoch with the best validation accuracy.

I tuned two settings on validation only, with seed 0: d in {32, 64, 128} and learning rate in {0.001, 0.003, 0.01}. Validation accuracy ranged from 40.8% to 42.7%; d = 64 with lr = 0.001 was best (42.7%, best epoch 9). All nine values are in `results/level1_bag_tuning.json`. I then trained that setting with seeds 0, 1, 2 and evaluated the test set once per seed.

### 7b. How it compares
Level 1 ties Level 0: 42.3 ± 0.5 vs 42.4 on validation and 38.8 ± 0.2 vs 39.2 on test. My expected number in the proposal was 45.0% validation accuracy, so the result came in about 2.7 points below it. Level 1 also has slightly lower macro-F1 on validation than Level 0 (39.6 vs 41.1), because it does badly on NeurIPS.

The average hides a change in which venues are right (validation recall, mean of 3 seeds):

| Venue | Level 0 | Level 1 |
|---|---|---|
| AAAI | 33.8 | 42.1 |
| ACL | 71.6 | 79.0 |
| CVPR | 68.6 | 69.8 |
| ICLR | 16.0 | 20.1 |
| ICML | 26.2 | 25.8 |
| NeurIPS | 38.2 | 16.8 |

Level 1 gains on AAAI, ACL and ICLR but loses more than half of its NeurIPS recall. In the seed 0 confusion matrix only 92 of 500 NeurIPS papers are predicted correctly; the rest spread across ICML (100), ACL (89), CVPR (79), AAAI (77) and ICLR (63). The largest single confusion is AAAI predicted as CVPR (134 papers). NeurIPS, ICML and ICLR are mixed together, as expected for venues that publish similar work.

![Training and validation loss, seed 0](figures/level1_bag_loss.png)

Training loss falls steadily from about 1.77 to 1.09 over the 10 epochs, while validation loss falls more slowly, from about 1.75 to 1.42, and never rises; it is still creeping down at epoch 10. The gap between the two curves grows after epoch 2 (about 0.3 at the end), so the model fits the training abstracts better than new ones, but it has not started to overfit. I kept epoch 9, which had the best validation accuracy, and because the validation curve is flat but still falling, more epochs might add a little.

### 7c. What works, what does not
- A larger learning rate overfit faster: with lr = 0.01 the best validation epoch was epoch 1, with lr = 0.003 it was epoch 2 to 4.
- A larger embedding (d = 128, 2.2M parameters) did not help (41.7 to 42.4 vs 42.7 for d = 64). More parameters did not beat the 12,000-abstract limit.
- The tuning gaps (up to about 2 points) are about the size of the seed noise (sd 0.5), so I cannot say any single setting is clearly better.
- The chosen setting peaked at epoch 9 of 10, so it may not have fully converged; I did not try more than 10 epochs.
- Validation (42.3) is about 3.5 points higher than test (38.8), and Level 0 shows the same gap (42.4 vs 39.2). My guess is the year split: validation is 2024 and test is 2025, so 2025 abstracts are further from the 2020–2023 training years and use words my vocabulary maps to "unknown". I have not tested this.

### 7d. What I will change
**Level 2.** I will fine-tune DistilBERT on Task A on Colab (expected validation accuracy 52%, from the proposal), with seeds 0, 1, 2, a small learning rate (2e-5), about 3 epochs chosen on validation, and I will report training time. Level 1 tied the baseline, so I expect the gain to come from pretraining rather than from model size, since my 2.2M-parameter bag did not beat the 1.1M one.

### 7e. What I have changed
| Level | Model | Val acc | Val macro-F1 | Test acc | Test macro-F1 |
|---|---|---|---|---|---|
| Level 0 | TF-IDF + logistic regression | 42.4 | 41.1 | 39.2 | 37.9 |
| Level 1 | Embedding bag, d = 64 | 42.3 ± 0.5 | 39.6 ± 0.4 | 38.8 ± 0.2 | 36.1 ± 0.0 |
| Level 2 | DistilBERT, fine-tuned | 48.0 ± 1.0 | 45.6 ± 0.1 | 45.7 ± 1.3 | 43.9 ± 0.3 |
Accuracy and macro-F1 in %, mean ± sd (population) over seeds 0, 1, 2. Chance: 16.7%.

Level 2 tuning (seed 0, validation): lr 2e-5 gave 48.3% (best epoch 3), lr 5e-5 gave 49.3% (best epoch 2), so I chose 5e-5.
Level 2 final runs: best epochs 2, 2, 3; 4.5 minutes per run on a Tesla T4; 66,367,494 parameters.

Per-venue recall on validation (%), mean of seeds:
| Venue | Level 0 | Level 1 | Level 2 |
|---|---|---|---|
| AAAI | 33.8 | 42.1 | 42.6 |
| ACL | 71.6 | 79.0 | 84.5 |
| CVPR | 68.6 | 69.8 | 77.1 |
| ICLR | 16.0 | 20.1 | 22.1 |
| ICML | 26.2 | 25.8 | 35.8 |
| NEURIPS | 38.2 | 16.8 | 25.8 |

Level 2 largest confusions on validation (mean count of 500, true -> predicted): AAAI -> CVPR 141, ICLR -> NeurIPS 132, NeurIPS -> ICML 87, NeurIPS -> CVPR 83.

Level 3, NeurIPS vs ICLR (chance 50%): accuracy %
| Model | Input | Validation | Test |
|---|---|---|---|
| TF-IDF + LR (C=0.5) | title only | 55.1 | 52.6 |
| TF-IDF + LR (C=5) | title + abstract | 57.3 | 53.8 |
| DistilBERT | title only | 55.7 ± 1.1 | 56.5 ± 1.4 |
| DistilBERT | title + abstract | 57.7 ± 0.4 | 56.6 ± 0.9 |
Reference pair ACL vs CVPR, TF-IDF + LR, validation: 94.5
TF-IDF title test: predicted NeurIPS for 636 of 1000 papers
TF-IDF title_abstract test: predicted NeurIPS for 812 of 1000 papers
Top neurips words (title + abstract): bayesian, bounds, guarantees, our results, multi, online, map, co, one, complexity, optimal, bound
Top iclr words (title + abstract): training, representation learning, representations, tasks, gradient, how, unsupervised, trained, networks, dependent, translation, architectures

Short Note: After looking at the table I came to determine certain things such as the value accuracy, value macro-F1, test accuracy, and test macro=f1 where significantly better than level 0 and level 1. Even do I expected 52% from Val accuracy, 48% is not way off. Definitely the pretraining helped because the scores improved once they where applied. 

**Level 3 question.** Can a model tell NeurIPS papers from ICLR papers due to their similiraties being so great, and what separates them? Level 1 recalled only 16.8% of NeurIPS and 20.1% of ICLR papers on validation. I will train a NeurIPS-vs-ICLR classifier, compare it with the 50% chance level, run it on title only and on title + abstract, and report which words and features separate the two venues. I kept this question from the proposal because Level 1 confirmed that these venues are the hardest to separate.

## 8. Level 3: Can any model tell NeurIPS from ICLR?

**Question.** Can a model tell NeurIPS papers from ICLR papers from their text, and does the abstract carry more of the difference than the title? (Kept from the proposal; Levels 1 and 2 confirmed ICLR is the hardest venue.)

**Setup.** Only NeurIPS and ICLR papers, same year split (train 4,000, validation 1,000, test 1,000; chance 50%). The two settings differ in one thing: title only vs title + abstract. TF-IDF + LR chooses C on validation (deterministic, one run); DistilBERT uses the Level 2 recipe with lr 2e-5 fixed in advance, seeds 0, 1, 2. Reference: ACL vs CVPR with the same TF-IDF recipe.

| Model | Input | Validation | Test |
|---|---|---|---|
| TF-IDF + LR (C=0.5) | title only | 55.1 | 52.6 |
| TF-IDF + LR (C=5) | title + abstract | 57.3 | 53.8 |
| DistilBERT | title only | 55.7 ± 1.1 | 56.5 ± 1.4 |
| DistilBERT | title + abstract | 57.7 ± 0.4 | 56.6 ± 0.9 |
| TF-IDF + LR, ACL vs CVPR (reference) | title + abstract | 94.5 | – |

Accuracy in %, from `results/level3_*.json` and `results/report_numbers.json`.

![Level 3: NeurIPS vs ICLR](figures/level3_neurips_iclr.png)

- The models lean to NeurIPS: TF-IDF (title + abstract) predicts NeurIPS for 812 of 1,000 test papers (ICLR recall 22.6%); DistilBERT is more balanced (ICLR recall 44.1 ± 2.5%, NeurIPS 69.1 ± 3.6%).
- Words: NeurIPS = bayesian, bounds, guarantees, online, complexity, optimal (theory); ICLR = training, representation learning, representations, gradient, unsupervised, architectures. Topic words, not style.
- Errors (`level3_errors.py`, validation only): 298 of 1,000 papers are wrong with all three seeds (190 ICLR -> NeurIPS, 108 NeurIPS -> ICLR). The ICLR papers always called NeurIPS are about RL bounds, causal discovery, online agents; the NeurIPS papers always called ICLR are about representations, self-attention, language models. See `results/level3_errors_val.json`.

**Answer.** Only barely: the best models tell NeurIPS from ICLR at about 57% where guessing gets 50% (vs 94.5% for ACL vs CVPR), and adding the abstract gives no gain on test beyond seed noise (DistilBERT 56.6 ± 0.9 vs 56.5 ± 1.4). **Limits:** one split, 4,000 training papers, DistilBERT not pretrained on scientific text, reference pair only TF-IDF on validation, and the label is where a paper was published, which many papers could fit either way.

## How to reproduce

Run from the repository folder, in this order. Levels 0 and 1 and the analysis run on a laptop CPU; Levels 2 and 3 (DistilBERT) need a GPU, so run them on Colab with `run_on_colab.ipynb` and copy the files it writes into `results/`.

```
pip install -r requirements.txt          # plus torch and transformers for Levels 1-3
python data_check.py                     # counts per venue and split, writes samples.md
python level0_task_a.py                  # Level 0 -> results/level0_task_a_{val,test}.json
python level1_bag.py                     # Level 1 -> results/level1_bag_*.json
python analyze_level1.py                 # Level 1 figure and tables
python level2_distilbert.py              # Level 2 (GPU, ~20 min) -> results/level2_distilbert_*.json
python level3_neurips_iclr.py            # Level 3 DistilBERT (GPU, ~10 min) -> results/level3_distilbert_*.json
python level3_tfidf_words.py             # Level 3 TF-IDF and top words (CPU) -> results/level3_tfidf_*.json
python analyze_levels.py                 # all tables for this README, figures/
python level3_errors.py                  # Level 3 errors -> results/level3_errors_val.json
python report_numbers.py                 # every number in the report -> results/report_numbers.json
node report/build_report.js              # report/report.docx (then export it to report.pdf)
```

## Data source

MustCite-Mini is a subset of the MustCite corpus of AI/ML papers (https://mustcite.com), prepared for this course.
See `data/README.md`.
