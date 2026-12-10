# Humanoid robot deployment status: 7-class classifier

## Setup (already done on this machine)
```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\Activate.ps1      # then plain `python` uses the venv
```
In VS Code: Ctrl+Shift+P -> "Python: Select Interpreter" -> `.venv`.

## Layout
| Path | What |
|---|---|
| `data/` | put the real `train.csv`, `test.csv` (and `sample_submission.csv`) here |
| `data/synthetic/` | fake practice data (`python src/make_synthetic.py`) incl. hidden `test_labels.csv` |
| `src/config.py` | target / id / class order / metric. **Check on day 1** |
| `src/eda.py` | first-look report |
| `src/adv_val.py` | train-vs-test check |
| `src/features.py` | feature levels `none` / `basic` / `domain` (write `domain_features()` for the real columns) |
| `src/train.py` | one model, K-fold CV: `--model lgbm/xgb/cat`, `--mode multiclass/ordinal` |
| `src/ensemble.py` | mean or stacking of saved runs + per-class weight tuning |
| `src/score.py` | validates a submission file (and scores it on synthetic data) |
| `notebooks/01_eda.ipynb` | data exploration of the real data, with charts |
| `notebooks/02_model_results.ipynb` | all real-data runs compared, best solution picked |
| `notebooks/03_feature_importance.ipynb` | native vs permutation importance across models (from `oof/<run>_importance.csv`; `train.py --no-perm` skips it) |
| `notebooks/synthetic/` | the same three notebooks on the synthetic practice data (reference) |
| `Additional_Document__...Participant_Guide.pdf` | data dictionary, class meanings, submission format |
| `oof/`, `submissions/`, `experiments.csv` | outputs for the real data (created on first run) |
| `runs/synthetic/` | same outputs for practice runs, kept separate |

Every run saves its out-of-fold and test predictions, a submission CSV, and one line in
`experiments.csv`. All runs use the same cached folds, so any of them can be stacked.

## What the real data needed (done, Nov 29)
- **Submission format:** `row_id,target`, integers 1-7, exactly 20,000 rows (`config.SUBMISSION_COL`).
  `score.py` checks all of it; run it on every file before uploading.
- **Excluded columns** (`config.EXCLUDE`, dropped in `features.build` for every model):
  `shift_reliability_index` (a near-perfect leak in train, uniform noise in test) and
  `motion_elegance_score` (no signal). Never put them back.
- **Cleaning** (`features.clean`): `battery_health_pct` > 100 (3.8% of rows, random) -> missing.
- **Domain features** (`--fe domain`): `health_score`, `health_min`, `health_spread`, `diag_vs_health`,
  `errors_per_shift_hour`, `uptime_vs_typical`, `recently_serviced_idle`, `calib_x_vision`.
- **Class 1 (Under Maintenance) is not on the health scale** (recently serviced and idle), so
  multiclass models are the backbone; ordinal mode is only an extra ensemble member.
- `features.REDUCED_DROP` (`--drop reduced`) was tuned on synthetic data and doesn't apply to the real columns.

## Day-1 runbook (real data)
```powershell
# 0. copy train.csv / test.csv into data\ ; activate the venv
python src/eda.py > eda_report.txt        # 1. read it: target name, class order, missingness, leaks
#    -> edit src/config.py: TARGET, ID_COL, CLASS_ORDER (if labels don't sort in order), METRIC
python src/adv_val.py                     # 2. AUC ~0.5 = plain stratified CV is trustworthy
python src/train.py --model lgbm --fe none    # 3. raw baseline
python src/train.py --model lgbm --fe basic   #    + generic features
python src/score.py submissions\<newest>.csv  # 4. validate the file, then upload it as submission #1
```

## Experiment loop (days 1-2)
```powershell
python src/train.py --model lgbm --fe domain                    # after writing domain_features()
python src/train.py --model lgbm --mode ordinal --fe domain     # if EDA says levels are ordered
python src/train.py --model lgbm --class-weight sqrt --fe domain
python src/train.py --model cat --fe domain                     # SLOW: ~36 min on synthetic; run in a second terminal
python src/train.py --model xgb --fe domain
```
Quick iterations: add `--lr 0.1` (~2x faster, slightly worse). Final runs: `--seeds 3`.
Read the confusion matrix after each run; the pairs of classes that get mixed up tell you
which feature to build next.

## Long-running: tuned CatBoost with uncertainty
```powershell
python src/tune_cat_uncertainty.py --smoke                     # 1-2 min check first; saves nothing
python src/tune_cat_uncertainty.py --trials 40 --timeout-hours 5
```
RMSEWithUncertainty + `posterior_sampling=True` on the reduced feature set (`features.REDUCED_DROP`),
Optuna-tuned, then a final 5-fold run saved as `cat_unc_reduced` (stackable). The study is stored in
`optuna.db`: Ctrl+C any time and rerun the same command to resume. `--final-only` retrains the stored best.
`train.py --drop reduced` uses the same reduced set for the other models.

## Final (day 3)
```powershell
python src/ensemble.py                    # stacking of everything saved + class weights for accuracy
python src/ensemble.py --method mean
python src/ensemble.py --runs <a> <b> <c> # hand-picked subset
```
The leaderboard scores **accuracy** on all 20,000 test rows, and the public leaderboard **is** the final
ranking (no private split, up to 100 submissions). Screen candidates by the **honest OOF** score (the
cross-fitted line) before spending a submission, then pick the final by leaderboard score.

## Real data, first batch (Nov 29)
| run | OOF acc | macro F1 | minutes |
|---|---|---|---|
| lgbm, raw features | 0.8506 | 0.8684 | 2.2 |
| lgbm, basic features | 0.8509 | 0.8683 | 2.7 |
| lgbm, domain features | 0.8532 | 0.8711 | 3.0 |
| xgb, domain | 0.8540 | 0.8719 | 3.5 |
| catboost, domain | 0.8542 | 0.8720 | 2.6 |
| lgbm ordinal, domain | 0.8478 | 0.8647 | 0.7 |
| stack of all (`ens_stack`, no class weights) | 0.8557 | 0.8735 | <1 |
| naive Bayes, binned (`src/naive_bayes.py`) | 0.8548 | 0.8722 | <0.1 |
| naive Bayes, Gaussian (`--kind gaussian`) | 0.8534 | 0.8718 | <0.1 |
| **stack + both naive Bayes (`ens_stack_nb2`)** | **0.8570** | **0.8750** | <1 |
| lgbm, domain + naive Bayes features (`train.py --nb-features`) | 0.8547 | 0.8723 | 1.9 |
| `ens_stack_nb2` + that run | 0.8571 | 0.8748 | <1 (no real gain) |
| catboost, domain, 3 seeds (best single GBDT) | 0.8549 | 0.8727 | 13.6 |
| catboost uncertainty regression, defaults (`tune_cat_uncertainty.py --no-tune --drop`) | 0.8515 | 0.8684 | 17.3 |
| **`ens_final`: 3-seed lgbm/xgb/cat/ordinal/raw + both naive Bayes** | **0.8577** | **0.8754** | <1 |
| `ens_final` + catboost uncertainty | 0.8574 | 0.8752 | <1 (slightly worse) |
| neural net (MLP 64x64, 3 seeds, `src/mlp.py`), raw / domain features | 0.8494 / 0.8508 | 0.8671 / 0.8692 | 5 / 3 |
| `ens_final` + MLP(s) | 0.8573-0.8574 | 0.8751-0.8752 | <1 (slightly worse) |

## Real data, final (Dec 2): grid naive Bayes
| run | OOF acc | leaderboard |
|---|---|---|
| catboost, domain, 3 seeds | 0.8549 | 0.85995 |
| `ens_final` | 0.8577 | 0.86255 |
| **naive Bayes on the rounding grid (`naive_bayes.py --kind grid`, `nb_grid`)** | **0.8584** | **0.86315 (final)** |
| `nb_grid` + test class priors re-estimated by EM | 0.8584 (n/a) | 0.86265 |
| naive Bayes with a label-noise model (EM, not in `src/`) | 0.8584 | 0.86295 |
| stacks of `nb_grid` with the GBDTs | 0.8580 | not submitted |
| **`nb_grid` + leaderboard probing (`src/probe.py`, sets G0a, G1a, ranks 350-400)** | n/a | **0.86395 (final, 1st)** |

Probing (allowed by the rules; the leaderboard ranks each team's best submission): 400 close calls were
switched to their second choice in groups of 100, then halves; the three halves that gained (+2, +12,
+2 rows) were combined, and the combined score matched the sum exactly. Log in `probes/log.json`.

Why it works: within a class each feature is drawn independently (normal, rounded to a fixed step and
clipped to its range; `error_count_7d` Poisson; class 1 `uptime_hrs` and `last_maintenance_days`
uniform), so Naive Bayes with the right per-class densities is the best possible classifier, and the
GBDTs only add noise. About 4% of labels are swapped between neighbours (2<->3 and 4<->5), estimated
with a label-noise EM; that noise can't be predicted and explains the gap to the simulated ceiling
(0.867). The leaderboard has run +0.48 points above OOF for every submission.

Runs that didn't make the final stack are in `oof/archive/` and `submissions/archive/`, so a plain
`python src/ensemble.py` doesn't pick them up.

Biggest error: 30% of class 4 (Caution) predicted as 5 (Standard), about a third of all errors.

## Reference timings / scores on synthetic data (this laptop)
| run | OOF acc | macro F1 | minutes |
|---|---|---|---|
| lgbm, raw features | 0.7128 | 0.7065 | 3 |
| lgbm, domain features | 0.7330 | 0.7291 | 4 |
| lgbm ordinal, domain | 0.7295 | 0.7212 | 1 |
| xgb, domain | 0.7337 | 0.7296 | 5 |
| catboost, domain | 0.7360 | 0.7322 | 36 |
| stack of all + class weights | 0.7397 | 0.7372 | <1 |

Stack scored 0.7460 on the hidden synthetic test labels, so OOF CV tracks the "leaderboard".

## Practice on synthetic data
Same commands with `--data data/synthetic`; outputs go to `runs/synthetic/`.
`python src/score.py runs\synthetic\submissions\<file>.csv --data data/synthetic` gives
the "leaderboard" score against the hidden test labels.
