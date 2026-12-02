# Website Fingerprinting on Tor Traffic — Team A+tention

Course project (Machine Learning, Fall 2026). From encrypted Tor traffic we can still see the
**direction and timing** of each packet. We use this to guess which website a user visited.

- **Closed-world:** the user visits only one of 95 monitored sites → 95-class classification
- **Open-world (multi-class):** the user may also visit unknown sites → 96 classes (95 monitored + 1 "unmonitored")

This repository contains the **main project** pipeline (Random Forest + 306 hand-crafted features).
Every number in the slides can be reproduced with the commands below.

---

## 1. Results at a glance

Random Forest, 306 features, CUT 14, **URL-level nested 5-fold CV**.
Mean ± sample std (ddof=1) over the 5 test folds, in %.

| Scenario | Accuracy | Macro-F1 | Precision | TPR | FPR |
|---|---|---|---|---|---|
| Closed-world (95 classes) | **79.28 ± 2.46** | 77.81 ± 2.36 | – | – | – |
| Open-world (96 classes) | 82.69 ± 1.99 | **77.13 ± 2.84** | 83.94 ± 2.09 | 74.25 ± 3.07 | **1.27 ± 0.20** |

- Closed-world ROC-AUC (micro) 0.972 · Open-world monitored-vs-unmonitored detection ROC-AUC 0.988
- TPR = monitored traces assigned to the **correct site**; FPR = unmonitored traces predicted as any monitored site
- Precision / F1 are macro averages over all classes

**Feature improvement** (same Random Forest, only the features change; `results/feature_steps.json`):

| Step | # Features | Closed Acc | Open Macro-F1 |
|---|---|---|---|
| 1. Statistics only | 265 | 59.22 | 54.97 |
| 2. + Early direction & bursts | 395 | 71.14 | 67.39 |
| 3. Remove redundant groups (`cumul`, `basic`, `ppsseq`) | 257 | 78.03 | 73.11 |
| 4. + Early inter-arrival times | 306 | 78.96 | 74.72 |
| Final (nested CV, tuned `max_features`) | 306 | **79.28** | **77.13** |

Steps 1–4 use `max_features="sqrt"` and non-nested 5-fold (exploration). Feature choice changed accuracy
by ~20 %p, more than the choice of model (Section 5.4).

---

## 2. Repository structure

```
ML_attention/
├── README.md
├── requirements.txt
├── datasets/                  ← put mon_standard.pkl and unmon_standard10.pkl here (not committed)
└── main_project/
    ├── data.py                ← load pickles, cut first N packets, URL-level fold split
    ├── features.py            ← trace → 444 candidate features (306 used, see DROP_GROUPS)
    ├── evaluate.py            ← metrics (accuracy, macro-F1, precision, TPR, FPR, ROC-AUC)
    ├── run_baseline.py        ← feature extraction + cache helper (load_features)
    ├── run_feature_steps.py   ← [Exp 1] feature improvement steps
    ├── run_final.py           ← [Exp 2] final model: nested CV + ROC/PR curves + confusion matrix
    ├── make_table.py          ←          result table from the nested-CV predictions
    ├── run_models.py          ← [Exp 3] comparison of course models (DT, k-NN, LR, MLP, Bagging, RF)
    ├── run_cut_compare.py     ← [Exp 4] how to treat the first 14 packets (bias check)
    ├── run_importance.py      ← [Exp 5] feature-group importance of the final RF
    ├── run_split_compare.py   ← [Exp 6] leakage check: random split vs URL-level split
    ├── analyze_bias.py        ← [Exp 7] bias check of the first 14 packets and the first gap after the cut
    ├── run_tune.py            ← [Explore] feature-group ablation + max_features (feature set of that time)
    ├── run_explore.py         ← [Explore] ideas tried with ExtraTrees (longer early window, early gaps, leaf size)
    ├── analyze_confusion.py   ← [Analysis] confused site pairs, per-URL accuracy of the final RF
    ├── analyze_knn.py         ← [Analysis] can k-NN fix the 0%-accuracy URLs?
    ├── make_figures.py        ← slide figures
    └── results/               ← reference outputs from our run (compare yours with these)
        ├── final_rf.json, final_rf_cut10.json, table_unified.md
        ├── feature_steps.json, models.json, table_models.md, cut_compare.json, importance.json
        ├── split_compare.json, bias_check.json, tune.json, explore.json, confusion_analysis.json
        ├── final.json, figures/  ← ExtraTrees nested CV (reference only, not a course model)
        ├── figures_rf/        ← ROC/PR curves and confusion matrix (CUT 14)
        ├── figures_rf_cut10/  ← same for CUT 10
        └── figures_slides/    ← figures used in the presentation
```

---

## 3. Setup

**Tested environment:** Apple M1 Mac (8 CPU cores), 8 GB RAM, macOS, Python 3.12.8,
numpy 2.2.2, scikit-learn 1.8.0, scipy 1.16.3, matplotlib 3.10.9.
Google Colab (12 GB RAM) should also work (8 GB is enough).

```bash
git clone https://github.com/dev-ldy03/ML_attention.git
cd ML_attention
pip install -r requirements.txt
# copy mon_standard.pkl and unmon_standard10.pkl into datasets/  (see datasets/README.md)
```

On the first run, the pickles are converted into a numpy cache (`main_project/cache/traces.npz`, ~0.5 GB)
and features are extracted (1–2 min). Later runs reuse the cache.

---

## 4. Reproduce

Run everything from `main_project/`. All scripts use fixed seeds (`random_state=0`, fold seed 42).

```bash
cd main_project

# [Exp 2] Final model — the main result (Section 1)                 ~35 min
python3 -u run_final.py
WF_CUT=10 python3 -u run_final.py        # same with CUT 10 (comparison)  ~35 min
python3 make_table.py                    # → results/table_unified.md

# [Exp 1] Feature improvement steps                                 ~10 min
python3 -u run_feature_steps.py          # → results/feature_steps.json

# [Exp 3] Model comparison — run each model in its own process       ~1 h total
for m in "Decision Tree" "k-NN" "Logistic Regression" "Random Forest" "MLP" "Bagging"; do
  python3 -u run_models.py "$m"
done                                     # → results/models.json

# [Exp 4] First-14-packet bias check                                ~15 min
python3 -u run_cut_compare.py            # → results/cut_compare.json

# [Exp 5] Feature-group importance                                  ~1 min
python3 -u run_importance.py             # → results/importance.json

# [Exp 6] Leakage check: random split vs URL-level split               ~5 min
python3 -u run_split_compare.py          # → results/split_compare.json

# [Exp 7] Bias check (first 14 packets, first gap after the cut)       ~3 min
python3 -u analyze_bias.py               # → results/bias_check.json

# Slide figures
python3 make_figures.py                  # → results/figures_slides/*.png
```

**Exploration and analysis scripts** (how we got to the final design; non-nested, same 5 folds)

```bash
python3 -u run_tune.py                   # group ablation + max_features → results/tune.json      ~10 min
python3 -u run_explore.py                # needs tune.json; ExtraTrees  → results/explore.json   ~3 min
python3 -u analyze_confusion.py          # needs results/oof_proba_rf.npz from run_final.py      ~2 min
python3 -u analyze_knn.py                # needs results/oof_proba_rf.npz (prints only)           ~3 min
WF_MODELS=et python3 -u run_final.py     # ExtraTrees nested CV → results/final.json, figures/    ~20 min
```

- `run_tune.py` reproduces the ablation on the feature set we had at that time (all candidates except
  `earlyiat`, 395 features), so it matches the step-2 → step-3 decision in Section 1.
- `run_explore.py` uses ExtraTrees (not taught in the course) because that was our working model during
  exploration; its results only guided the feature design, the final model is Random Forest.
- `WF_MODELS=et` runs the same nested CV with ExtraTrees: closed 80.01%, open macro-F1 77.25%, FPR 1.38%.
  It is slightly better than Random Forest (79.28% / 77.13% / 1.27%), but we report Random Forest because
  ExtraTrees was not covered in the course.

Times are for the M1 / 8 GB machine above.

- **Interrupted?** Run the same command again. `run_final.py` and `run_models.py` save a checkpoint
  after every fold and skip finished folds; the other scripts skip finished steps.
- **Check your run:** compare `results/table_unified.md` with the committed version.
  Small differences in the last decimal can appear with other library versions.
- `run_models.py` must be called **one model per process** (running k-NN and Logistic Regression in
  the same process crashed with a segfault on our machine).
- `run_models.py` also defines AdaBoost, SVM (RBF) and Gradient Boosting, but we did **not** finish
  them within the project time, so they are not reported.

---

## 5. Method

### 5.1 Data and preprocessing
| | Monitored | Unmonitored |
|---|---|---|
| Traces | 19,000 (95 sites × 10 URLs × 20 visits) | 10,000 |
| Used in | closed + open | open only |

- **CUT 14:** the first 14 packets (indices 0–13) are removed and the time of the next packet is reset to 0.
  The instructor reported that this segment has the same direction pattern in 99.98% of monitored traces
  (a data-collection artifact). We also found that its **timing alone** separates monitored from
  unmonitored with ROC-AUC 1.000 (`run_cut_compare.py`), so we drop it.

### 5.2 Evaluation protocol
- **URL-level 5-fold:** for each site, its 10 subpages are split 2 per fold. All 20 visits of a URL stay
  in the same fold, so the model is always tested on **subpages it has never seen**.
  Unmonitored traces are split evenly by trace.
- **Nested CV (final model):** outer 5 folds for testing; inside each outer-train set, an inner 4-fold CV
  picks `max_features` ∈ {sqrt, 0.1, 0.2} (closed: accuracy, open: macro-F1). The test fold is never used for any choice.
- Prediction = class with the highest probability (argmax). A threshold on P(unmonitored) was also tuned
  in the inner CV, but it did not improve test F1, so the argmax result is reported.

### 5.3 Features (306)
| Group | # | Description |
|---|---|---|
| `early_dir` | 100 | direction (+1/−1) of the first 100 packets after the cut |
| `early_burst` | 20 | signed length of the first 20 bursts (runs of same-direction packets) |
| `early_t` | 10 | time to reach the 10th, 20th, …, 500th packet |
| `earlyiat` | 49 | log inter-arrival times of the first 50 packets (first gap at the cut boundary excluded) |
| `time` | 28 | duration, inter-arrival statistics (all / out / in), arrival-time quantiles |
| `burst` | 27 | burst count, burst-length statistics and histogram per direction |
| `burstseq` | 30 | incoming burst lengths resampled to 30 points |
| `conc` / `concseq` | 6 / 30 | outgoing packets per 20-packet chunk: statistics / resampled sequence |
| `pps` | 6 | packets-per-second statistics |

Removed after ablation: `cumul` (103, cumulative direction curve), `basic` (5, packet counts),
`ppsseq` (30) — removing each raised closed-world accuracy.

### 5.4 Model choice
Only models taught in the course are used. All six models get the same 306 features and the same
URL-level folds; inside each outer fold, the next fold is the validation set for hyperparameters
(`results/table_models.md`).

| Model | Closed Acc | Open Macro-F1 | Precision | TPR | FPR |
|---|---|---|---|---|---|
| **Random Forest** | **78.99** | **77.13** | **83.94** | **74.25** | **1.27** |
| Bagging | 75.38 | 73.73 | 79.02 | 72.00 | 3.02 |
| MLP | 72.54 | 70.68 | 73.98 | 70.09 | 3.98 |
| Logistic Regression | 70.61 | 67.32 | 71.76 | 65.77 | 4.79 |
| k-NN | 66.21 | 62.05 | 63.49 | 64.02 | 17.05 |
| Decision Tree | 64.95 | 61.35 | 64.08 | 60.91 | 9.87 |

- Decision Tree → Bagging: +10.4 %p (averaging trees reduces variance).
- Bagging → Random Forest: +3.6 %p. The only difference is the random feature subset at each split,
  which makes trees more diverse when many features are redundant.
- Early-loading feature groups account for 49% of the final RF's impurity importance (`results/importance.json`).

---

## 6. Limitations
- **Unseen subpages are the main bottleneck.** With the same Random Forest and features, a random trace-level
  split gives 94.4% closed-world accuracy, but the URL-level split gives 79.1% (`results/split_compare.json`). About 8% of URLs get 0% accuracy
  because they look unlike the other subpages of their site.
- Feature-group selection (Exp 1) used the same 5 folds as scoring, so it is outside the nested loop.
- Timing features may still carry a small part of the monitored/unmonitored collection difference.
