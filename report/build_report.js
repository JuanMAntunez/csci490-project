// Builds report/report.docx in IEEE conference format (US Letter, two columns, Times New Roman 10 pt).
//   node report/build_report.js        (run from the repository folder)
// Every number below is copied from results/*.json (see results/report_numbers.json).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  WidthType, BorderStyle, SectionType, LevelFormat, VerticalAlign,
} = require("docx");

const ROOT = path.join(__dirname, "..");
const FONT = "Times New Roman";
const COL = 5040; // one column = 3.5 in in DXA

// ---------- helpers ----------
// inline markup: *italic*, **bold**, ^sup^
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), superScript: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({
  children: runs(text, { size: 20 }), alignment: AlignmentType.JUSTIFIED,
  indent: { firstLine: 202 }, spacing: { after: 0, line: 228 }, ...opts,
});
const roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"];
let hNum = 0, sNum = 0;
const H1 = (text, numbered = true) => {
  if (numbered) { hNum++; sNum = 0; }
  return new Paragraph({
    children: [new TextRun({ text: (numbered ? roman[hNum - 1] + ". " : "") + text, smallCaps: true, font: FONT, size: 20 })],
    alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true,
  });
};
const H2 = (text) => {
  const letter = String.fromCharCode(65 + sNum++);
  return new Paragraph({
    children: [new TextRun({ text: `${letter}. ${text}`, italics: true, font: FONT, size: 20 })],
    spacing: { before: 100, after: 40 }, keepNext: true,
  });
};
let figNum = 0, tabNum = 0;
function figure(file, caption, widthIn = 3.45) {
  const [wpx, hpx] = { // pixel sizes of the saved PNGs
    "per_venue_recall.png": [1397, 685], "confusion_level2_val.png": [897, 882],
    "level2_distilbert_loss.png": [1078, 682], "level3_neurips_iclr.png": [1242, 687],
  }[file];
  const w = Math.round(widthIn * 96), h = Math.round(w * hpx / wpx);
  figNum++;
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(ROOT, "figures", file)),
        transformation: { width: w, height: h },
        altText: { title: `Fig. ${figNum}`, description: caption, name: file } })],
    }),
    new Paragraph({
      alignment: AlignmentType.JUSTIFIED, spacing: { after: 140 },
      children: runs(`Fig. ${figNum}.  ${caption}`, { size: 16 }),
    }),
  ];
}
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(title, header, rows, widths, note) {
  tabNum++;
  const cell = (t, w, opts = {}) => new TableCell({
    width: { size: w, type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 20, bottom: 20, left: 50, right: 50 },
    borders: { top: opts.top ? thin : none, bottom: opts.bottom ? thin : none, left: none, right: none },
    children: [new Paragraph({ alignment: opts.left ? AlignmentType.LEFT : AlignmentType.CENTER,
      keepNext: !opts.bottom || !!opts.top, keepLines: true,
      children: runs(t, { size: 16, bold: !!opts.bold }) })],
  });
  const n = rows.length;
  const tbl = new Table({
    width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
    alignment: AlignmentType.CENTER,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], { top: true, bottom: true, bold: true, left: i === 0 })) }),
      ...rows.map((r, k) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], { bottom: k === n - 1, left: i === 0 })) })),
    ],
  });
  const out = [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 140, after: 0 }, keepNext: true,
      children: [new TextRun({ text: `TABLE ${roman[tabNum - 1]}`, font: FONT, size: 16 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true,
      children: [new TextRun({ text: title, smallCaps: true, font: FONT, size: 16 })] }),
    tbl,
  ];
  out.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 40, after: 140 },
    children: runs(note || "", { size: 16 }) }));
  return out;
}
const ref = (n, text) => new Paragraph({
  children: [new TextRun({ text: `[${n}]\t`, font: FONT, size: 16 }), ...runs(text, { size: 16 })],
  tabStops: [{ type: "left", position: 360 }], indent: { left: 360, hanging: 360 },
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 40 },
});

// ---------- content ----------
const title = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Which Conference Is This Paper From? Venue Prediction from Titles and Abstracts, and the Limits of Telling NeurIPS from ICLR", font: FONT, size: 44 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 },
    children: [new TextRun({ text: "Juan Antunez", font: FONT, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 },
    children: [new TextRun({ text: "CSCI 490-B9 Deep Learning, Department of Computer Science", italics: true, font: FONT, size: 20 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 },
    children: [new TextRun({ text: "Northern Illinois University, DeKalb, IL, USA", italics: true, font: FONT, size: 20 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 280 },
    children: [new TextRun({ text: "Code and results: github.com/JuanMAntunez/csci490-project", font: FONT, size: 18 })] }),
];

const abs = (label, text) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 100 },
  children: [new TextRun({ text: label, bold: true, italics: true, font: FONT, size: 18 }),
    ...runs(text, { size: 18, bold: true })],
});

const body = [
  abs("Abstract—", "We predict which of six AI conferences (AAAI, ACL, CVPR, ICLR, ICML, NeurIPS) published a paper, given only its title and abstract. On MustCite-Mini, 18,000 papers split by year (train 2020 to 2023, validation 2024, test 2025), a TF-IDF and logistic regression baseline reaches 39.2% test accuracy, an embedding bag trained from scratch ties it at 38.8%, and a fine-tuned DistilBERT reaches 45.7%, averaged over three seeds, where guessing gets 16.7%. Every model recognizes ACL and CVPR papers, but NeurIPS, ICML and ICLR are mixed together. For Level 3 we asked whether any model can tell NeurIPS from ICLR. The best models reach about 57% against 50% for guessing, while the same recipe separates ACL from CVPR at 94.5%. Adding the abstract to the title changes DistilBERT test accuracy by 0.1 points, which is within the seed noise. From this text, the two venues can be told apart only a little better than by chance."),
  abs("Index Terms—", "text classification, venue prediction, TF-IDF, DistilBERT, fine-tuning, scientific documents"),

  H1("Introduction"),
  P("Given the title and abstract of a machine learning paper, which of six conferences published it: AAAI, ACL, CVPR, ICLR, ICML or NeurIPS? A model that answers this helps an author who is choosing where to submit, and a reader or search engine that sorts papers by community. The task is hard because the venues overlap: ACL (language) and CVPR (vision) have their own vocabulary, but NeurIPS, ICML and ICLR publish the same kind of machine learning paper, and AAAI publishes a bit of everything. We train and test forward in time (train 2020 to 2023, choose on 2024, test once on 2025), so the test papers are newer than anything seen in training. A TF-IDF and logistic regression baseline (Level 0) gets 39.2% test accuracy; an embedding bag trained from scratch (Level 1) ties it at 38.8 ± 0.2%; a fine-tuned DistilBERT (Level 2) reaches 45.7 ± 1.3%, against 16.7% for guessing. Past the average, all models do well on ACL and CVPR and poorly on ICLR, whose papers are mostly predicted as NeurIPS. Our Level 3 question asks whether any model can separate NeurIPS from ICLR at all. The answer is: barely. The best models reach about 57% where guessing gets 50%, and the abstract adds nothing beyond the title on the test set."),

  H1("Related Work"),
  P("Medvet et al. [1] recommend publication venues from a paper’s title and abstract alone, matching the topics of the paper with those of candidate venues, so that the system can be used before the paper is finished. We use the same input but classify among six closely related venues and test on papers from a later year than the training data."),
  P("Schaefermeier et al. [2] rank venues with TF-IDF features, logistic regression and topic models from non-negative matrix factorization, and argue that such simple models are competitive and easier to explain. Our Level 0 is the same TF-IDF and logistic regression family, and we use its word weights in Level 3 to explain what separates NeurIPS from ICLR."),
  P("Joulin et al. [3] (fastText) show that averaging word embeddings and applying a linear classifier is a strong and fast text classifier. Our Level 1 embedding bag is this architecture, trained from scratch on 12,000 abstracts and without the n-gram features of [3]."),
  P("BERT [4] pretrains a Transformer encoder on unlabeled text and fine-tunes it with one added output layer; DistilBERT [5] distills BERT into a model with 40% fewer parameters that keeps most of its accuracy. Our Level 2 fine-tunes DistilBERT because it fits a free Colab T4 GPU in under five minutes per run; we did not try a model pretrained on scientific text."),

  H1("Data"),
  P("We use MustCite-Mini [6], a subset of the MustCite search engine built on AI and machine learning papers. It has 18,000 papers from six venues and six years (2020 to 2025), 500 papers per venue and year, each with a title, an abstract, its venue and its year. The model input is the title, a period and the abstract; the output is one of the six venues."),
  P("The split is fixed by the course and by year: training is 2020 to 2023 (12,000 papers), validation is 2024 (3,000) and test is 2025 (3,000). Every venue has 2,000 training, 500 validation and 500 test papers, so the classes are balanced and guessing gets 16.7%. Splitting by year is the realistic setting: a deployed model sees papers newer than its training data, and 2025 has topics that 2020 barely had. Our data check (data_check.py) confirmed these counts and that every venue appears in every split. Reading three samples of each venue (samples.md) showed what the models later confirmed: ACL and CVPR abstracts name their field (language, translation, images, detection), NeurIPS, ICML and ICLR abstracts look alike, and AAAI covers every topic."),
  ...table("Papers per venue and split (data_check.py)",
    ["Split", "Years", "Per venue", "Total"],
    [["Train", "2020\u20132023", "2,000", "12,000"],
     ["Validation", "2024", "500", "3,000"],
     ["Test", "2025", "500", "3,000"]],
    [1200, 1280, 1280, 1280],
    "Each of the six venues (AAAI, ACL, CVPR, ICLR, ICML, NeurIPS) has 500 papers per year."),

  H1("Methods"),
  P("All levels read the data with the course’s mustcite.py, choose every setting on validation, and evaluate the test set once per final model and seed. Each neural model is trained with seeds 0, 1 and 2."),
  H2("Level 0: TF-IDF and Logistic Regression"),
  P("The given baseline (level0_task_a.py) turns each text into TF-IDF features of words and word bigrams (terms in at least 3 training documents, sublinear term frequency) and fits a multinomial logistic regression with C = 5. It is deterministic, so it has one run."),
  H2("Level 1: Embedding Bag Trained from Scratch"),
  P("The text is lowercased, split into words and cut at 256 tokens. The vocabulary has 17,323 ids: the words seen at least 3 times in training, plus padding and unknown. An embedding layer maps each token to a d-dimensional vector, a mean over the non-padding tokens gives one vector per paper, and a linear layer gives six venue logits. With d = 64 the model has 1,109,062 trainable parameters. We train with cross-entropy and AdamW (weight decay 0.0001, batch 64) for up to 10 epochs and keep the epoch with the best validation accuracy. We tried d in {32, 64, 128} and learning rate in {0.001, 0.003, 0.01} with seed 0 on validation; the nine results ranged from 40.8% to 42.7%, and d = 64 with learning rate 0.001 was best (42.7%, epoch 9). The model trains on a CPU (level1_bag.py)."),
  H2("Level 2: Fine-Tuned DistilBERT"),
  P("We fine-tune distilbert-base-uncased [5] (6 Transformer layers, pretrained on English Wikipedia and BookCorpus). The [CLS] vector of the last layer (768 numbers) goes through one new linear layer to six logits; all 66,367,494 parameters are trained. Inputs are cut at 256 word pieces. We use AdamW (weight decay 0.01), batch 32, mixed precision, a linear warmup over the first 10% of steps followed by linear decay, and 3 epochs, keeping the epoch with the best validation accuracy. We tried learning rates of 0.00002 and 0.00005 with seed 0 on validation (48.3% and 49.3%) and chose 0.00005. The best epochs of the three seeds were 2, 2 and 3 (level2_distilbert.py)."),

  ...table("Settings of Levels 0\u20132 (chosen on validation)",
    ["", "Level 0", "Level 1", "Level 2"],
    [["Input", "words + bigrams", "words, 256 max", "word pieces, 256"],
     ["Model", "TF-IDF + LR", "embedding bag", "DistilBERT + linear"],
     ["Parameters", "\u2013", "1,109,062", "66,367,494"],
     ["Tried", "given (C = 5)", "d: 32, 64, 128; lr: 0.001, 0.003, 0.01", "lr: 0.00002, 0.00005"],
     ["Chosen", "C = 5", "d = 64, lr = 0.001", "lr = 0.00005"],
     ["Epochs", "\u2013", "best of 10", "best of 3"],
     ["Batch", "\u2013", "64", "32"],
     ["Hardware", "CPU", "CPU", "T4 GPU, 4.5 min/run"]],
    [1000, 1100, 1520, 1420],
    "lr is the learning rate. Files: results/level1_bag_tuning.json, results/level2_distilbert_tuning.json."),
  H1("Experiments and Results"),
  P("**Metric.** We report accuracy and macro-F1 from evaluate_a(), and the confusion matrix. The classes are balanced, so accuracy is meaningful and guessing gets 16.7%; macro-F1 shows whether a model gives up on some venues. **Hardware.** Level 0 and Level 1 run on a laptop CPU; Level 2 runs on a free Colab Tesla T4 GPU in 4.5 minutes per run. **Seeds.** Levels 1 and 2 use seeds 0, 1 and 2; we report the mean ± the population standard deviation."),
  ...table("Main results on Task A (%), mean ± sd over three seeds",
    ["Level and model", "Val acc", "Val F1", "Test acc", "Test F1"],
    [["0  TF-IDF + LR", "42.4", "41.1", "39.2", "37.9"],
     ["1  Embedding bag", "42.3 ± 0.5", "39.6 ± 0.4", "38.8 ± 0.2", "36.1 ± 0.0"],
     ["2  DistilBERT", "**48.0 ± 1.0**", "**45.6 ± 0.1**", "**45.7 ± 1.3**", "**43.9 ± 0.3**"]],
    [1420, 905, 905, 905, 905],
    "F1 is macro-F1. Guessing gets 16.7%. Level 0 is deterministic (one run). Files: results/level0_task_a_{val,test}.json, level1_bag_seed{0,1,2}_{val,test}.json, level2_distilbert_seed{0,1,2}_{val,test}.json."),
  P("Table III is the main result. Level 1 ties Level 0 (42.3 vs 42.4 on validation, 38.8 vs 39.2 on test), which is within one standard deviation. Level 2 is clearly better: 5.6 points over Level 0 on validation and 6.5 points on test, several times the seed standard deviation (at most 1.3). All three levels lose 2 to 4 points from validation (2024) to test (2025), which fits the year split: 2025 is further from the training years. Our proposal expected 45% for Level 1 and 52% for Level 2 on validation; both came in lower (42.3% and 48.0%)."),
  ...figure("level2_distilbert_loss.png", "Level 2 training and validation loss per epoch, seed 0. Validation loss is lowest at epoch 2 (1.245) and rises at epoch 3 (1.253) while training loss keeps falling, so epoch 2 is kept.", 3.3),
  P("Fig. 1 shows where Level 2 stops: validation loss is lowest after epoch 2 and rises slightly after epoch 3, while training loss keeps falling (from 1.35 to 0.89). The model starts to overfit within three epochs, so choosing the epoch on validation matters."),
  P("**Past the average.** Fig. 2 shows recall per venue on validation. Level 2 recognizes ACL (84.5%) and CVPR (77.1%) papers, and its gain over Level 1 comes mostly from CVPR (+7.3 points), ICML (+10.0) and NeurIPS (+9.0). ICLR stays close to guessing at every level (16.0%, 20.1% and 22.1%). Level 1 lost more than half of the NeurIPS recall of Level 0 (16.8% vs 38.2%), and Level 2 recovers only part of it (25.8%). The test set shows the same pattern (ICLR recall 23.3% for Level 2, ACL 81.7%)."),
  ...figure("per_venue_recall.png", "Recall per venue on validation (%), mean of three seeds for Levels 1 and 2. The dashed line is guessing (16.7%)."),
  P("The Level 2 confusion matrix (Fig. 3) names the errors. The largest are AAAI predicted as CVPR (141 of 500 papers, mean of seeds), ICLR predicted as NeurIPS (132), NeurIPS predicted as ICML (87) and NeurIPS predicted as CVPR (83). AAAI papers on vision look like CVPR papers, and the three general machine learning venues are mixed together. The ICLR and NeurIPS confusion is the one we study in Level 3."),
  ...figure("confusion_level2_val.png", "Level 2 (DistilBERT) confusion matrix on validation, mean counts over three seeds. Rows are the true venue, columns the predicted venue; each row has 500 papers.", 3.2),

  H1("Level 3: Can Any Model Tell NeurIPS from ICLR?"),
  P("**Question.** Can a model tell NeurIPS papers from ICLR papers using their title and abstract, and does the abstract carry more of the difference than the title? This is the question our proposal named, and we kept it because Levels 1 and 2 confirmed it: ICLR recall never passes 23% on validation, and ICLR predicted as NeurIPS is the second largest confusion of Level 2. If even a model trained only on this pair fails, the limit is in the data, not in the six-way task."),
  P("**Setup.** We keep only NeurIPS and ICLR papers, with the same year split: 4,000 training, 1,000 validation and 1,000 test papers, 50% each, so guessing gets 50%. The two settings differ in one thing, the input: the title alone, or the title and abstract (the Level 2 input). Everything else is fixed. We use two models. TF-IDF and logistic regression (level3_tfidf_words.py) chooses C from {0.5, 1, 2, 5, 10} on validation for each input (0.5 for the title, 5 for title and abstract) and is deterministic. DistilBERT (level3_neurips_iclr.py) uses the Level 2 recipe with a two-class head and a learning rate of 0.00002 fixed in advance, 3 epochs with the best one chosen on validation, and seeds 0, 1 and 2; one run takes 0.3 minutes (title) or 1.4 minutes (title and abstract) on a T4. As a reference, the same TF-IDF recipe on the easy pair ACL vs CVPR gets 94.5% on validation."),
  ...table("NeurIPS vs ICLR accuracy (%); guessing gets 50%",
    ["Model", "Input", "Validation", "Test"],
    [["TF-IDF + LR", "title", "55.1", "52.6"],
     ["TF-IDF + LR", "title + abstract", "57.3", "53.8"],
     ["DistilBERT", "title", "55.7 ± 1.1", "56.5 ± 1.4"],
     ["DistilBERT", "title + abstract", "57.7 ± 0.4", "56.6 ± 0.9"],
     ["TF-IDF + LR (ACL vs CVPR)", "title + abstract", "94.5", "–"]],
    [1500, 1240, 1150, 1150],
    "DistilBERT: mean ± sd over seeds 0, 1, 2. TF-IDF is deterministic (one run). The last row is a reference pair, evaluated on validation only. Files: results/level3_tfidf_{title,title_abstract}_{val,test}.json, level3_distilbert_{title,title_abstract}_seed{0,1,2}_{val,test}.json, report_numbers.json."),
  ...figure("level3_neurips_iclr.png", "Level 3: NeurIPS vs ICLR accuracy for each model and input. Error bars are the sd over three seeds (DistilBERT only). The dashed line is guessing; the dotted line is ACL vs CVPR with the same TF-IDF recipe."),
  P("**Result.** Table IV and Fig. 4 show that every setting is above 50% but none is far above it: the best test accuracy is 56.6 ± 0.9% (DistilBERT, title and abstract), 38 points below the ACL vs CVPR reference. Adding the abstract helps on validation (+2.2 points for TF-IDF, +2.0 for DistilBERT) but not on test (+1.2 and +0.1); for DistilBERT the test difference is far smaller than the seed standard deviation (0.9 to 1.4). The models also lean towards NeurIPS: TF-IDF with title and abstract predicts NeurIPS for 812 of the 1,000 test papers, so its ICLR recall is 22.6%. DistilBERT is more balanced (ICLR recall 44.1 ± 2.5%, NeurIPS 69.1 ± 3.6% on test), but Table V shows that all four settings recall NeurIPS better than ICLR, and that adding the abstract mostly shifts predictions towards NeurIPS."),
  ...table("Recall per venue in the NeurIPS vs ICLR task, test (%)",
    ["Model", "Input", "ICLR", "NeurIPS", "Pred. NeurIPS"],
    [["TF-IDF + LR", "title", "39.0", "66.2", "636"],
     ["TF-IDF + LR", "title + abstract", "22.6", "85.0", "812"],
     ["DistilBERT", "title", "52.0 ± 0.7", "60.9 ± 2.8", "545"],
     ["DistilBERT", "title + abstract", "44.1 ± 2.5", "69.1 ± 3.6", "625"]],
    [1000, 1160, 940, 940, 1000],
    "Pred. NeurIPS: how many of the 1,000 test papers are predicted as NeurIPS (500 are). DistilBERT: mean ± sd over three seeds; counts are seed means, rounded. File: results/report_numbers.json."),
  P("**What separates them.** The largest TF-IDF weights for NeurIPS are theory words (bayesian, bounds, guarantees, online, complexity, optimal); those for ICLR are about learning representations (training, representation learning, representations, gradient, unsupervised, networks, architectures). These are topic words, not writing style, and both venues publish both topics, so they are tendencies that many single papers do not follow."),
  P("**The errors.** To see whether the errors have a pattern, we read the validation papers that DistilBERT (title and abstract) gets wrong with all three seeds (level3_errors.py; validation only). There are 298 of the 1,000: 190 ICLR papers predicted as NeurIPS and 108 NeurIPS papers predicted as ICLR, while 449 are right with every seed and on 253 the seeds disagree. Table VI shows examples. The ICLR papers that are always called NeurIPS are about reinforcement learning bounds, causal discovery and online agents, which are the NeurIPS topics found by the TF-IDF weights; the NeurIPS papers that are always called ICLR are about representations, self-attention and language models. These papers are not mislabeled: each one simply has the topic that is more typical of the other venue."),
  ...table("Validation papers DistilBERT gets wrong with all three seeds",
    ["True", "Title (first by paper id)"],
    [["ICLR", "Horizon-free reinforcement learning in adversarial linear mixture MDPs"],
     ["ICLR", "Federated causal discovery from heterogeneous data"],
     ["ICLR", "Online information acquisition: hiring multiple agents"],
     ["NeurIPS", "Unveiling the hidden structure of self-attention via kernel principal component analysis"],
     ["NeurIPS", "Learning complete protein representation by dynamically coupling of sequence and structure"],
     ["NeurIPS", "A critical evaluation of AI feedback for aligning large language models"]],
    [760, 4280],
    "Each paper was predicted as the other venue by every seed. File: results/level3_errors_val.json."),
  P("**Answer.** Only barely: the best models tell NeurIPS from ICLR at about 57% where guessing gets 50% (against 94.5% for ACL vs CVPR), and the abstract adds no measurable accuracy over the title on the test set; the papers every seed gets wrong carry the typical topic of the other venue. **Limits.** This is one year split with 4,000 training papers; DistilBERT was not pretrained on scientific text and its learning rate was not tuned for this pair; the reference pair was run only with TF-IDF and only on validation; and the label is where a paper was published, not where it could have been: many papers fit both venues, which would set a ceiling that no text model can pass. We did not measure that ceiling, for example by labeling papers ourselves."),

  H1("Discussion and Conclusion"),
  P("**What worked.** Pretraining was the only change that moved accuracy: DistilBERT beat the baseline by 6.5 test points, with gains on ACL, CVPR and ICML. We think the reason is that its word representations were learned on far more text than our 12,000 training abstracts. Level 1 supports this: a bag of word vectors learned only from our data tied TF-IDF, and doubling its size (d = 128) did not help. Choosing epochs on validation also mattered, since DistilBERT overfits after two epochs."),
  P("**What did not.** Level 1 did not beat Level 0, and both neural levels missed the numbers we expected in the proposal (by 2.7 and 4.0 points on validation). Level 1 lost most of its NeurIPS recall. No model learned to recognize ICLR, and Level 3 shows that even a model trained only on NeurIPS and ICLR barely separates them, so the ceiling for the six-way task is set by these three general machine learning venues."),
  P("**Limits.** All results come from one fixed split, a single validation year and a single test year, and three seeds; differences of 1 to 2 points are within the noise. Level 2 tuned only the learning rate (two values) and at most 3 epochs, and inputs were cut at 256 tokens. We did not log the Level 1 training time. The label is the venue of publication, which may not be a property of the text."),
  P("**Next steps.** We would try SciBERT, which is pretrained on scientific papers; use the citation graph of MustCite-Mini, since whom a paper cites may separate communities better than its words; read 20 NeurIPS and ICLR errors by hand to see whether a person could tell them apart; and treat NeurIPS, ICML and ICLR as one class to measure how much of the remaining error they account for."),

  H1("References", false),
  ref(1, "E. Medvet, A. Bartoli, and G. Piccinin, “Publication venue recommendation based on paper abstract,” in *Proc. IEEE 26th Int. Conf. Tools with Artificial Intelligence (ICTAI)*, 2014, pp. 1004–1010."),
  ref(2, "B. Schaefermeier, G. Stumme, and T. Hanika, “Towards explainable scientific venue recommendations,” arXiv:2109.11343, 2021."),
  ref(3, "A. Joulin, E. Grave, P. Bojanowski, and T. Mikolov, “Bag of tricks for efficient text classification,” in *Proc. 15th Conf. European Chapter of the ACL (EACL)*, 2017, pp. 427–431."),
  ref(4, "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” in *Proc. NAACL-HLT*, 2019, pp. 4171–4186."),
  ref(5, "V. Sanh, L. Debut, J. Chaumond, and T. Wolf, “DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter,” arXiv:1910.01108, 2019."),
  ref(6, "MustCite-Mini, a subset of the MustCite paper search engine (https://mustcite.com), prepared for CSCI 490-B9, Northern Illinois University, Fall 2026; see data/README.md in the repository."),

  H1("AI Tool Use", false),
  P("I used Claude (Anthropic) through VS Code to write code: data_check.py, level1_bag.py, level2_distilbert.py, level3_neurips_iclr.py, level3_tfidf_words.py, analyze_level1.py, analyze_levels.py, report_numbers.py and level3_errors.py, and to organize the README and the slides. Claude also drafted this report from my README and results files. I ran every script myself (Levels 2 and 3 on Colab), checked that each number in this report matches a file in results/, chose the Level 3 question, and checked the interpretation of the results.", { indent: { firstLine: 0 }, alignment: AlignmentType.LEFT }),
];

// ---------- document ----------
const page = { size: { width: 12240, height: 15840 },
  margin: { top: 1080, bottom: 1440, left: 900, right: 900, header: 0, footer: 0 } };
const doc = new Document({
  creator: "Juan Antunez",
  title: "Which Conference Is This Paper From?",
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  sections: [
    { properties: { page }, children: title },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: 360, equalWidth: true } },
      children: body },
  ],
});
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(path.join(__dirname, "report.docx"), buf);
  console.log("wrote report/report.docx");
});
