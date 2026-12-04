**Salvador Cabeças, nº 20260659**
# Baseline Predictive Pipeline -- ETAI

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                  # entry point: train, evaluate and save the model
├── predict.py               # entry point: predict a new CSV with the saved model (week 10)
├── config.yaml               # all tunable settings live here
├── requirements.txt
├── src/
│   ├── data.py               # loading
│   ├── preprocessing.py      # row-preserving cleaning (incl. domain-rule checks), training-only de-duplication, deployable preprocessing pipeline, and the split that locks the final test set away (week 4)
│   ├── model.py               # model construction (incl. the oblique random forest and AdaBoost builders, week 6; XGBoost, week 8) + VoteSelector, the feature-selection step (week 8) + build_pipeline(): preprocessing + selection + model as one estimator (week 5)
│   ├── evaluate.py           # stratified k-fold cross-validation, out-of-fold report + fairness check (week 4), corrected paired test to compare two models (week 6), several metrics and out-of-fold probabilities (week 7)
│   ├── tuning.py             # hyperparameter tuning with Optuna + nested cross-validation (week 5)
│   └── results.py            # saves each run's report to disk, and its scores to the runs table (week 7)
├── results/                  # created automatically -- one report per run + runs.csv, the table of all runs (not tracked in git)
├── models/                   # created automatically -- model.joblib, the final fitted pipeline (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    ├── compas_new_people.csv  # 20 people without the target, to try predict.py
    └── README.md              # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 3 | EDA + preprocessing -- diagnose the data, then fix it | `src/data_diagnostics.py` (missingness-mechanism test via chi-square + Cramér's V, domain-rule invalid-value detection, two-way duplicate check) and `src/preprocessing.py` (leak-safe category cleanup, mechanism-matched imputation with `_was_missing` indicators for MNAR columns, a deployable `ColumnTransformer`, **and** the train/test split itself, all in the one file rather than split across two) replace the old naive `dropna()`/`pd.get_dummies()` preprocessing; encoder/scaler pair (target encoding + standard scaling) chosen by an empirical grid over 15 repeated splits, checked against the runner-up with a paired comparison so the win isn't just noise; three redundant columns (found via correlation + VIF) dropped; `config.yaml` gains `diagnostics` and `preprocessing` sections -- see "Preprocessing decisions" below. Threshold-independent metrics (ROC-AUC/PR-AUC) and a calibration check are deliberately **not** added yet -- not yet |
| 4 | Preprocessing inside the pipeline + cross-validation -- evaluating a model honestly | A **locked final test set** (20%, stratified, seed 42) is set aside by `split_dev_test()` (replaces `split_train_test()`) and never scored; models are now judged by **stratified 5-fold cross-validation** of the whole pipeline (preprocessing + model) on the development set, reported per fold with mean ± std and the train-validation gap; the classification report and fairness check now use out-of-fold predictions; target encoding switched to scikit-learn's cross-fitting `TargetEncoder` (a row's own label never leaks into its own encoding), encoder/scaler set by hand in `config.yaml` (target encoding + robust scaling, reasons in the comments); **two fixes** in `clean_dataset()`: genuine `NaN`s in categorical columns were being turned into the string `"nan"` (a fake category), so 229 `c_charge_degree` gaps were never imputed or flagged -- fixed in `config.yaml` alone: `"nan"` added to `diagnostics.placeholder_tokens` (the category cleanup's last step turns listed tokens into `NaN`, after its text conversion); and it no longer drops rows -- de-duplication moved to a separate, training-only `drop_duplicate_rows()` (run before the dev/test split), so the same cleaning can run on new data where every row needs a prediction; `src/data_diagnostics.py` removed -- its one cleaning function (`flag_invalid_values`) moved into `preprocessing.py`, and the EDA-only checks (missingness test, duplicate counts) live in the EDA notebooks, not in every pipeline run; `dummy` (majority-class) model added as the floor to beat, and `random_forest` registered (sensible defaults, untuned); the final model is refit on the whole development set after CV; `config.yaml` gains `test_set` and `cv` sections -- see "Model evaluation" below |
| 5 | Hyperparameter tuning without leakage | New `src/tuning.py`: hyperparameters are tuned with **Optuna** (seeded TPE sampler) on the development set only -- every candidate is scored by stratified 5-fold CV of the **whole** pipeline (preprocessing re-fit in every fold of every trial), on the same folds for every candidate; the tuning procedure is estimated honestly by **nested cross-validation** (the tuning repeated inside each outer CV fold, scored on the outer fold it never saw), whose out-of-fold predictions now feed the classification report and fairness check; the reported "best trial" score is shown next to the nested one as an optimism check; the final model is the tuned pipeline refit on all development rows; `build_pipeline()` in `src/model.py` now builds the preprocessing + model `Pipeline` (one place to add a learned step later); `config.yaml` gains a `tuning` section (on/off, trials, inner folds, seed, one search space per model type) and the model becomes the decision tree; `optuna` added to `requirements.txt`. The locked test set is still untouched -- see "Hyperparameter tuning" below |
| 6 | Ensembles in depth: random forest, oblique random forest, AdaBoost | Two new model types in `src/model.py`: `oblique_random_forest` (a forest of oblique trees built from scikit-learn parts -- every tree splits on its own random sparse linear combinations of the features, via `SparseRandomProjection` inside `BaggingClassifier`) and `adaboost` (AdaBoost over decision trees of a chosen depth; stumps by default), both registered in `_MODELS`; the random forest is now the model `main.py` runs (200 trees, all CPU cores); `config.yaml` gains search spaces for the three ensembles -- the forests tune tree size (`max_depth`, `min_samples_leaf`) and decorrelation (`max_features` / number of combinations) but not the number of trees, AdaBoost tunes its base trees' depth, its number of rounds and its learning rate; `corrected_paired_test()` in `src/evaluate.py` compares two models scored on the same folds (Nadeau & Bengio's corrected paired t-test), so a "winner" is only called when the difference is bigger than fold-to-fold noise; `scipy` listed in `requirements.txt` (it already came with scikit-learn, so nothing new to install) -- see "Ensembles" below |
| 7 | Gradient boosting + evaluating with probabilities | Three new model types in `src/model.py`: `gradient_boosting` (scikit-learn's `GradientBoostingClassifier`: each shallow tree fits the gradient of the log-loss left by the trees before it), `hist_gradient_boosting` (the same idea on binned features: much faster on large data, and it handles missing values itself) and `naive_bayes` (`GaussianNB`, a fast probabilistic baseline); gradient boosting is now the model `main.py` runs, each with its search space in `config.yaml`; evaluation now reports **several metrics** (accuracy, balanced accuracy, precision, recall, F1, F-beta, ROC-AUC, PR-AUC) and one **selection metric** (`cv.selection_metric`, ROC-AUC) that tuning maximises and runs are ranked by; out-of-fold **probabilities** (not just labels) feed the reports, with a confusion matrix; `class_weight: balanced` in the commented examples of the models that support it; new `save_scores()` in `src/results.py`: every run adds a row to `results/runs.csv` (the model and its settings, the score on each fold, the no-model floor and the untuned score on the same folds), so any two runs on the same data and folds can be compared with `corrected_paired_test()`; the printed output was reorganised to be easier to read, with the full tables in the results file (optional: keep your own format if you prefer) -- see "Model evaluation" below |
| 8 | XGBoost + feature selection | New model type `xgboost` (`XGBClassifier`, from the `xgboost` package: gradient boosting with extra regularisation, multi-threaded, handles missing values itself), now the model `main.py` runs, with its search space in `config.yaml`; **feature selection** as a learned step of the Pipeline: new `VoteSelector` class in `src/model.py` (a random forest, gradient boosting and an L1 logistic regression vote; features with at least `min_votes` votes are kept), placed between `"prep"` and `"model"` by `build_pipeline()` when the new `feature_selection` section of `config.yaml` switches it on, so it is re-fitted on the training rows of every fold (never on the rows it is scored on); with tuning on, `select__min_votes` is tuned with the model and assessed by nested CV; the pipeline caches fitted preprocessing and selection steps during a run (`Pipeline(memory=...)`, a temporary folder deleted at the end), so tuning doesn't refit them in every trial; the final model's kept features are printed, and the scoreboard records the selection setting -- see "Feature selection" below |
| 9 | Making the pipeline work beyond COMPAS (option A: Adult income) | `main.py` takes the config file as an argument (`python main.py config_adult.yaml`; with no argument it runs `config.yaml`, the COMPAS pipeline, with the same numbers as before); new `config_adult.yaml` with Adult's own cleaning rules, features, sensitive attribute and output folder (`results_adult/`); new `diagnostics.placeholder_columns`: placeholder tokens such as `?` become missing values in any listed text column (before, only the columns under `canonical_categories` were cleaned); the existing score compared in the fairness report is now optional and set in the config (`data.benchmark`, COMPAS's `score_text`) instead of being hard-coded; new `src/predict.py` predicts label-free data after the final refit (`predictions/adult_new_predictions.csv`, one row per input row); the run report records which config file was used -- see "Week 9: Beyond COMPAS" below |
| 10 | Missing values + a deployable pipeline | The numeric imputer is a config choice (`preprocessing.imputation.numeric_strategy`): `median`, `mean`, `knn` (`KNNImputer`), `iterative` (MICE with one completed dataset, `IterativeImputer`) or `random_forest` (the missForest idea: `IterativeImputer` with a random forest per column); the numeric columns are now scaled **before** they are imputed (scalers ignore gaps when fitting, and KNN needs one scale); none of the imputers looks at the target, so they also run on new data; the runs table and report record the imputer; `main.py` **saves the final fitted pipeline** to `models/model.joblib`; new **`predict.py`**: `python predict.py new.csv predictions.csv` cleans the file with the same rules (no rows dropped) and writes one row per input row (id, probability, prediction); `data/compas_new_people.csv` to try it -- see "Missing values" and "Predicting new data" below |
| 11 | Outliers and anomaly detection | New `AnomalyScore` class in `src/preprocessing.py`: an Isolation Forest or a Local Outlier Factor (`novelty=True`, so it can score new rows) fitted on the training rows of each fold, which appends an `anomaly_score` column (higher = more unusual) to the preprocessed features; `build_pipeline()` places it right after `"prep"` (before feature selection, which can keep or drop it) when the new `anomaly` section of `config.yaml` sets `method` to `isolation_forest` or `lof` (`none` by default); the runs table, the printed header and the report record the anomaly method; nothing changes in `predict.py`: the saved Pipeline already contains the fitted detector -- see "Anomaly scores" below |

## Preprocessing decisions

*(Written straight from the diagnosis in `Practical/W3/notebooks/01_eda_introduction.ipynb`; the preprocessing walkthrough is in `Practical/W4/notebooks/02_preprocessing.ipynb`. This is the summary.)*

| Column(s) | Issue found | Mechanism | What was done |
|---|---|---|---|
| `age` | 2.0% missing | MCAR | median impute, no indicator needed |
| `juv_fel_count` | 3.0% missing | MCAR | median impute, no indicator needed |
| `priors_count` | ~7% missing (incl. placeholder tokens) | MNAR -- tied to `age_cat` | median impute + `priors_count_was_missing` flag |
| `c_charge_degree` | 3.2% missing | MNAR -- tied to `age_cat` | mode impute + `c_charge_degree_was_missing` flag |
| `race` | ~1% missing (placeholder tokens) | MCAR | mode impute, no indicator (excluded from model features anyway) |
| `sex` | ~1.5% missing (incl. placeholder tokens) | MCAR | mode impute, no indicator needed |
| `age`, `decile_score`, `juv_fel_count`, `priors_count` | invalid values (out-of-range or negative) | domain rule | converted to `NaN` before imputation |
| `sex` / `race` / `c_charge_degree` / `score_text` | inconsistent category spelling (casing, whitespace, abbreviations) | data entry | canonicalized to one spelling per category |
| whole rows | 72 exact-duplicate rows, all sharing a repeated `id` | data entry | dropped, kept first occurrence |
| `prior_offenses`, `age_in_months`, `juvenile_total` | redundant with other columns (correlation r=1.00, or -- for `juvenile_total` -- an exact sum caught only by VIF) | multicollinearity | dropped |

**Encoder/scaler pair:** chosen by hand in `config.yaml` -- **target encoding** (compact, informative and **robust scaling** (median/IQR, so the few extreme counts don't set the scale). The alternatives (`onehot`/`ordinal`/`count`, `none`/`standard`/`minmax`) are one config change away.


## Hyperparameter tuning

*(Walkthrough: `Practical/W5/notebooks/04_hyperparameter_tuning.ipynb`.)* With `tuning.enabled: true` in `config.yaml`, `python main.py` also:

1. **Nested cross-validation** -- for each of the 5 outer CV folds, runs a full Optuna study on the outer-training rows only (each trial = 5-fold CV of the whole pipeline), refits the best candidate on those rows and scores it on the outer-validation fold. This is the honest estimate of the tuned model.
2. **Tuning on the whole development set** -- the same study, once, on every development row: these are the hyperparameters the final model uses.

The best trial's score is printed too, but it is **optimistic** (the maximum of many noisy CV scores) -- report the nested one. Search spaces live in `config.yaml` under `tuning.search_spaces`, one per model type, keyed by Pipeline parameter name (`model__max_depth`); a model without a search space can't be tuned until you add one. Cost: `(cv.n_splits + 1) x n_trials x tuning.n_splits` fits.

## Ensembles

Set `model.type` in `config.yaml` to choose the model; each type has a commented `params` example and its own search space under `tuning.search_spaces`.

| `model.type` | What it is | Search space (what the tuner chooses) |
|---|---|---|
| `random_forest` | many deep-ish trees on bootstrap samples, random features at every split, averaged | `max_depth`, `min_samples_leaf`, `max_features` |
| `oblique_random_forest` | the same, but each tree splits on random linear combinations of the features | the trees' `max_depth`, `min_samples_leaf`; `n_components` (combinations per tree) |
| `adaboost` | shallow trees built in sequence, each focused on the rows the previous ones got wrong; weighted vote | base-tree depth, `n_estimators`, `learning_rate` |

The forests' `n_estimators` is fixed in `params`, not tuned: more trees never overfit, they only cost time. Tuning an ensemble takes minutes per run (900 fits with the default settings) -- while testing, use a small `tuning.n_trials` or `tuning.enabled: false`.

## Model evaluation

**Metrics.** `cv.metrics` lists what every run reports; `cv.selection_metric` is the one that matters: tuning maximises it and the scoreboard ranks runs by it. The default is **ROC-AUC**: it scores how well the model *ranks* people by risk, without choosing a threshold, so COMPAS's own 1-10 risk score can be judged the same way. Accuracy, precision, recall and F1 depend on the threshold that turns a probability into a yes/no (0.5 in this pipeline). `fbeta_<beta>` is F-beta: `fbeta_2` counts recall twice as much as precision.

**The scoreboard.** Every `python main.py` adds one row to `results/runs.csv` (`save_scores()` in `src/results.py`): the run id, the data file, the model, whether it was tuned, the encoder and scaler, the model's params (and the tuned ones), the selection metric with its mean and std, the **untuned** score of the same model, the **no-model floor** (a dummy on the same folds) and the score on each fold (`fold_1` ... `fold_5`, from nested CV when tuning is on). The console prints the runs on the same data and metric, best first. The full report of each run is in `results/run_<run id>.txt`.

Two runs can only be compared if they used the **same data, cleaning and folds**: when you change the data file, the cleaning rules or `cv.random_state`, delete `results/runs.csv` and start a new table. (You could make this more automatic.) To compare two runs, from the project root:

```python
import pandas as pd
from src.evaluate import corrected_paired_test

runs = pd.read_csv("results/runs.csv")
folds = [c for c in runs.columns if c.startswith("fold_")]
corrected_paired_test(runs.loc[0, folds], runs.loc[1, folds], test_train_ratio=1 / 4)   # rows 0 and 1; 5-fold: 1 / (5 - 1)
```

It returns the mean difference, the folds the first run wins, t and the p-value.

## Feature selection

Set `feature_selection.enabled` in `config.yaml` to add the `"select"` step between preprocessing and the model. `VoteSelector` fits three models on the training rows (a random forest, gradient boosting, and an L1-penalised logistic regression); each votes for the features it finds useful (above-average importance, or a non-zero coefficient), and features with at least `min_votes` votes are kept. Because it learns from the labels, it lives **inside** the Pipeline and is re-fitted in every fold; selecting features on all rows before cross-validation would make the score optimistic. With tuning on, `feature_selection.search_space` is added to the model's search space, so `min_votes` is chosen with the model's hyperparameters and assessed by nested CV. The features the final model keeps are printed at the end of each run.

**XGBoost** is a separate package: see "Installing XGBoost" below if `import xgboost` fails.

## Missing values

Gaps in categorical columns are filled with the most frequent value. For numeric columns, `preprocessing.imputation.numeric_strategy` chooses how:

| `numeric_strategy` | Fills a gap with | Notes |
|---|---|---|
| `median` / `mean` | the column's median / mean on the training rows | fast baselines |
| `knn` | the mean of the `n_neighbors` most similar rows | needs scaled columns (the pipeline scales first) |
| `iterative` | a prediction from the other numeric columns, refined over `max_iter` rounds (MICE, one completed dataset) | |
| `random_forest` | the same, with a random forest per column (missForest) | the slowest |

All of them are fitted on the training rows of each fold, inside the Pipeline, and none uses the target, so the same imputer runs on new data in `predict.py`. They only see the numeric columns. The `<col>_was_missing` flags (`mnar_indicator_sources`) keep the fact that a value was missing, for the columns where that is informative.

## Anomaly scores

Values that break a domain rule are **invalid** and become gaps (`diagnostics.validity_rules`). An **anomaly** is different: a row whose *combination* of values is unusual (e.g. very young with many priors), even when each value is valid. Anomalies are real people, so they are not deleted (a deployed model can't delete a person either). Instead, the pipeline can add how unusual each row is as an extra feature:

| `anomaly.method` | Score | Notes |
|---|---|---|
| `none` | -- | default |
| `isolation_forest` | the theory's s(x): about 0.5 for ordinary rows, close to 1 for anomalies | no scaling needed, fast |
| `lof` | the Local Outlier Factor: about 1 for ordinary rows, well above 1 for anomalies | distance-based, so it runs after scaling; `n_neighbors` must be larger than the largest group of identical rows, or the score explodes |

The detector is fitted on the training rows of each fold, inside the Pipeline, and doesn't use the target, so it runs unchanged on new data. `contamination` isn't used: it only moves the yes/no cut, and the pipeline keeps the score itself.

**Comparing runs:** the scoreboard ranks every run on the same data, whatever its preprocessing. To measure what one setting adds (an imputer, an anomaly method, feature selection), compare two runs that differ only in that setting.

## Predicting new data

At the end of every run, `main.py` saves the final model (the whole fitted Pipeline: imputers, encoders, the anomaly detector if any, selected features and model, refit on all development rows) to `models/model.joblib` (`output.model_path` in `config.yaml`; each run overwrites it). To predict a CSV with the same columns as the training data (the target isn't needed):
```bash
python predict.py data/compas_new_people.csv predictions.csv
```
The output has one row per input row: the id, the probability and the prediction (at 0.5). The new file is cleaned with the rules in `config.yaml` and never de-duplicated: every row gets a prediction.

## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run.

**When `requirements.txt` changes** (a week adds a package -- e.g. week 5 adds `optuna`), reinstall once, with the venv active: `pip install -r requirements.txt`. Otherwise `python main.py` fails with `ModuleNotFoundError`. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Installing XGBoost

`xgboost` is in `requirements.txt`, so `pip install -r requirements.txt` (venv active) installs it. On its own: `pip install xgboost`. Check it worked, with the venv active:
```bash
python -c "import xgboost; print(xgboost.__version__)"
```

**Windows:** nothing extra: `pip install xgboost` installs a ready-made version. If it fails to build or install, update pip first (`python -m pip install --upgrade pip`) and make sure your Python is 64-bit (`python -c "import struct; print(struct.calcsize('P') * 8)"` should print 64).

**macOS:** XGBoost needs the **OpenMP** library (for running on several CPU cores), which macOS doesn't ship. If `import xgboost` fails with `XGBoostError`, `Library not loaded: libomp.dylib` or similar:
1. install [Homebrew](https://brew.sh) if you don't have it (the command is on its home page);
2. run `brew install libomp`;
3. open a **new** terminal, activate the venv, and try the import again.

Works on both Apple Silicon (M1/M2/M3/M4) and Intel Macs. If you use conda instead of a venv, `conda install -c conda-forge xgboost` installs XGBoost together with its OpenMP library.

**Linux:** on most distributions `pip install xgboost` just works. Two things can go wrong:
- it downloads a very large extra package (`nvidia-nccl-...`, a few hundred MB) for NVIDIA GPUs. If you have no NVIDIA GPU, or the download is too slow, install the CPU-only version instead: `pip install xgboost-cpu` (the code is identical: still `import xgboost`). If you do this, replace `xgboost` with `xgboost-cpu` in your copy of `requirements.txt`, so a reinstall doesn't fetch the large package again.
- a very old distribution may have no ready-made version and try to compile it. Update pip first (`python -m pip install --upgrade pip`); recent releases need glibc 2.28 or newer (Ubuntu 20.04+, Debian 10+, Fedora 29+).

**In a notebook (Jupyter / VS Code): `No module named 'xgboost'`, although you installed it.** The notebook runs on a different Python from the one `pip` installed into (e.g. you installed into the venv, but the notebook uses the system Python). Either:
- install from inside the notebook, into the Python it actually uses: run `%pip install xgboost` in a cell, then **restart the kernel**; or
- make your venv available as a kernel, once, with the venv active:
  ```bash
  pip install ipykernel
  python -m ipykernel install --user --name etai --display-name "ETAI (venv)"
  ```
  then choose **ETAI (venv)** as the notebook's kernel. The notebook then sees every package in `requirements.txt`.

To check which Python a notebook is using: `import sys; print(sys.executable)`. In the terminal: `which python` (macOS/Linux) or `where python` (Windows). They should point into the same `venv` folder.

## Environment Troubleshooting

Two Windows issues come up often enough to note here -- if you hit either, this saves you re-diagnosing it from scratch.

**PowerShell blocks the venv activation script, every new terminal.** The `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` line above only fixes it for that one terminal window -- close it and it's back. For a fix that actually sticks across sessions, run this **once**, instead:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
If it still doesn't stick (common on locked-down school/lab machines with a Group Policy that resets it on every logon), skip PowerShell entirely: use **Git Bash** (`source venv/Scripts/activate`) or **cmd.exe** (`venv\Scripts\activate.bat`) instead -- neither is affected by PowerShell's execution policy.

**Windows blocks the terminal/Python from reading or writing files in Documents (or Desktop/Pictures).** Shows up as an "Access is denied" error, or a silent failure to create/update a file, only when the project sits inside one of those folders. Two independent settings can cause this -- check both:
- **Windows Security -> Virus & threat protection -> Manage ransomware protection** -- turn off **Controlled folder access**, or add your terminal/Python/editor to its allowed-apps list.
- **Settings -> Privacy & security -> File system** -- make sure the terminal/Python has access.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, diagnoses and cleans the data (week 3), locks the final test set away, cross-validates preprocessing + model on the development set (week 4), tunes the model's hyperparameters if `tuning.enabled` is on (week 5 -- see "Hyperparameter tuning" above; minutes, not seconds, for the ensembles), and prints, in order:
- the model, the selection metric and the CV design; the size of the development set and of the locked test set (which is **not** used)
- **Default hyperparameters**: the cross-validation score on the selection metric, the train-validation gap (how much better the model looks on rows it trained on: a large gap means it memorised) and the no-model floor
- with tuning on, **Tuning**: the nested cross-validation score (the honest score of the tuned model) and the chosen hyperparameters
- **All metrics**: mean ± std of every metric
- **Scoreboard**: this run next to the earlier runs on the same data and metric, best first
- the final model (refit on all development rows), the features it keeps (with feature selection on), where the full report was saved and where the model was saved for `predict.py`

The full detail -- per-fold tables for every metric, the tuning report, the out-of-fold confusion matrix and classification report, the false-positive-rate-by-race comparison with COMPAS's own score -- goes to the results file.

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Push to GitHub via Terminal

Standard workflow, from the project's root folder, with the venv active:
```bash
git add .
git commit -m "short description of what changed"
git push
```

**If `git push` asks for a password and rejects your normal GitHub password:** GitHub no longer accepts account passwords for git over HTTPS -- you need a **Personal Access Token (PAT)** instead.
1. On GitHub: **Settings -> Developer settings -> Personal access tokens -> Tokens (classic)** -> **Generate new token**, with at least `repo` scope.
2. When `git push` prompts for a password, paste the token instead (username stays your GitHub username).
3. So you're not asked every time: `git config --global credential.helper manager` (Windows, usually already set up by Git for Windows) or `git config --global credential.helper store` (caches it in plaintext -- fine on a personal machine, not a shared one).

Alternative: set up an SSH key once (`ssh-keygen -t ed25519`, then add the public key under **GitHub -> Settings -> SSH and GPG keys**) and use the repo's SSH remote URL (`git@github.com:...`) instead of HTTPS -- no token to manage or renew.

## Dataset

See `data/README.md`.

## My experiments (Salvador)

### Week 4: preprocessing and cross-validation

| Model | Encoder | CV validation (mean ± std) | Gap | FPR African-American / Caucasian |
|---|---|---|---|---|
| Logistic regression | target | 0.672 ± 0.013 | +0.003 | 0.26 / 0.13 |
| Logistic regression | onehot | 0.670 ± 0.016 | +0.002 | 0.30 / 0.16 |
| Decision tree | target | 0.611 ± 0.015 | +0.084 | 0.35 / 0.25 |

Week 3 (single split, decision tree): test accuracy 0.657.

- One change tested: target encoder vs one-hot. The accuracy difference (0.002) is well below one standard deviation, so it is noise. One-hot raised false positives for every group, so the target encoder stays.
- CV changes the picture: the week 3 score of 0.657 came from one optimistic split (with older preprocessing). Under CV the tree scores 0.611 and overfits (gap +0.084). Logistic regression beats it by about 4 standard deviations, so it becomes the model.
- Removing race from the features does not remove the disparity: African-Americans still get about twice the false positive rate of Caucasians.

### Weeks 5-6: hyperparameter tuning and ensembles

All five models tuned with Optuna (30 trials, 5 inner folds) and scored with nested CV on the same 5 outer folds. For logistic regression I added a search space for `C` (log scale, 0.0001 to 100), the week 5 challenge. The test set is still untouched.

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Optimism | Chosen hyperparameters |
|---|---|---|---|---|---|
| Logistic regression | 0.672 ± 0.013 (+0.003) | 0.673 ± 0.016 (+0.004) | 0.678 | +0.002 | C=0.0715 |
| Decision tree | 0.611 ± 0.015 (+0.084) | 0.675 ± 0.020 (+0.009) | 0.680 | -0.000 | max_depth=9, min_samples_leaf=101, criterion=gini |
| Random forest | 0.652 ± 0.019 (+0.081) | 0.678 ± 0.014 (+0.011) | 0.683 | +0.004 | max_depth=22, min_samples_leaf=42, max_features=0.5 |
| Oblique random forest | 0.650 ± 0.009 (+0.113) | 0.682 ± 0.014 (+0.011) | 0.683 | -0.000 | max_depth=4, min_samples_leaf=2, n_components=10 |
| AdaBoost | 0.676 ± 0.012 (+0.006) | 0.682 ± 0.016 (+0.005) | 0.684 | -0.000 | max_depth=4, n_estimators=220, learning_rate=0.0251 |

- Tuning helped the models that were overfitting. The tree went from 0.611 to 0.675 and its gap dropped from +0.084 to +0.009, and both forests gained about 3 points. AdaBoost and logistic regression barely moved because they weren't overfitting in the first place. For logistic regression the gain is basically zero: the outer folds picked C anywhere between 0.035 and 1.77 and the score stayed the same. A linear model on 10 features doesn't have much variance for regularisation to remove.
- The chosen hyperparameters fit how each model works. The forest keeps deep trees (max_depth=22) but needs at least 42 people per leaf, so it stops memorising single cases and lets the averaging deal with the rest. AdaBoost goes the other way: fairly weak trees (depth 4), a small learning rate and more rounds.
- No model really wins. AdaBoost has the best mean (0.682), but the corrected paired t-test gives p between 0.26 and 0.86 against every other model, and against the oblique forest it only wins 2 of the 5 folds. Everything ends around 0.68, so the limit looks like the features, not the model. I keep the random forest: it's tied with the best, and it's the model in the upstream config, so my config stops conflicting on every merge.
- The number I report is the nested score (random forest 0.678 ± 0.014), not the best trial (0.683). The best trial is the maximum of 30 noisy CV scores, so part of it is luck. The optimism is small on average (+0.004 for the forest), but per fold it goes from -0.013 to +0.031, so with 5 folds that average is mostly noise. Fold 2 is the hard one for every model (about 0.65-0.66) and it's also where the tuning was most optimistic.
- Fairness looks like week 4. Every model gives African-Americans about twice the false positive rate of Caucasians (random forest 0.30 vs 0.17, COMPAS 0.45 vs 0.23). Logistic regression has the lowest rates (0.25 vs 0.12), but the ratio is still about 2x, so it seems to predict "reoffends" less often overall rather than being fairer.

### Week 7: boosting and the scoreboard

Every model below was tuned with Optuna (30 trials, 5 inner folds) and scored with nested CV on the same 5 outer folds, one run per model in `results/runs.csv`. Logistic regression and the dummy have no search space, so they only have the untuned score. The test set is still untouched.

**Selection metric: ROC-AUC.** COMPAS is used to rank people by risk, and ROC-AUC measures exactly that ranking (how often someone who reoffended gets a higher score than someone who didn't), without depending on the 0.5 cut-off. Where to put the threshold is a separate decision, and here it's closer to a policy choice than a modelling one, so I don't want the metric to fix it for me. It's also less noisy than accuracy when comparing models fold by fold, which was the problem last week.

| Model | Untuned | Tuned (nested CV) | Floor (dummy) |
|---|---|---|---|
| Gradient boosting | 0.727 | 0.728 ± 0.014 | 0.500 |
| HistGradientBoosting | 0.717 | 0.728 ± 0.015 | 0.500 |
| Random forest | 0.684 | 0.727 ± 0.016 | 0.500 |
| Oblique random forest | 0.686 | 0.727 ± 0.015 | 0.500 |
| AdaBoost | 0.723 | 0.727 ± 0.014 | 0.500 |
| Logistic regression | 0.718 | not tuned | 0.500 |
| Decision tree | 0.612 | 0.716 ± 0.015 | 0.500 |
| Naive Bayes | 0.685 | 0.705 ± 0.012 | 0.500 |
| Dummy | 0.500 | not tuned | 0.500 |

Best model (gradient boosting) against each of the others, corrected paired t-test on the 5 outer folds:

| Gradient boosting vs | Mean diff | Folds won | p |
|---|---|---|---|
| HistGradientBoosting | +0.000 | 3/5 | 0.976 |
| Random forest | +0.001 | 3/5 | 0.561 |
| Oblique random forest | +0.002 | 4/5 | 0.405 |
| AdaBoost | +0.002 | 4/5 | 0.336 |
| Logistic regression | +0.010 | 5/5 | 0.035 |
| Decision tree | +0.013 | 5/5 | 0.027 |
| Naive Bayes | +0.023 | 5/5 | 0.004 |

Tuning mattered most for the models that were overfitting: the tree went from 0.612 to 0.716 and both forests gained about 4 points, while gradient boosting barely moved (0.727 to 0.728), so its default settings were already close to what this data needs. After tuning, the five ensembles end up within 0.002 of each other, and against the other four the test gives p between 0.34 and 0.98, so gradient boosting has the best mean but there's no real winner among them.

What changes with ROC-AUC is that the test can now separate the best model from the simpler ones. Gradient boosting beats logistic regression, the tuned tree and Naive Bayes in all 5 folds, with p below 0.05, while last week, with accuracy, the best model couldn't be separated from any other (p between 0.26 and 0.86). The gain over logistic regression is still small (+0.010), though. Naive Bayes is the weakest real model: even tuned it flags very few people (recall 0.25, precision 0.74), probably because it treats correlated features like `age` and `age_cat` as independent.

`config.yaml` now runs gradient boosting, as the week 7 notebook asks. It's also the top of my scoreboard, but given the tests above I'd treat it as tied with the other ensembles.

### Week 8: XGBoost and feature selection

I ran XGBoost tuned twice on the same 5 folds (30 Optuna trials, nested CV): once without feature selection and once with the `VoteSelector`, where `select__min_votes` is tuned together with the model.

| Run | Features used | Untuned | Tuned (nested CV) |
|---|---|---|---|
| XGBoost, selection off | 10 | 0.724 | 0.727 ± 0.016 |
| XGBoost, selection on | 2 (`age`, `priors_count`) | 0.721 | 0.725 ± 0.013 |

Corrected paired t-test, selection on vs off on the same outer folds: mean difference -0.0025, selection wins 1 of 5 folds, p = 0.40.

Without selection, tuned XGBoost scores 0.727, the same as gradient boosting, HistGradientBoosting, AdaBoost and the two forests, so it just joins the group of tied ensembles from last week. With selection, the final model keeps only 2 of the 10 features (`age` and `priors_count`) and the score stays basically the same: the difference is -0.0025 and the test gives p = 0.40, so the smaller model is as good as the full one. The chosen `min_votes` changes from fold to fold (2, 1, 2, 1, 2 in the outer folds and 3 for the final model), which shows the score barely depends on how many features are kept: most of the useful information in COMPAS is in age and prior offences, and features like `age_cat` mostly repeat it. Unlike the notebook example with 20 noise columns, there is no noise to remove here, so selection doesn't improve the score, it only makes the model simpler. I'd keep selection on, because a model that uses 2 features instead of 10 gives the same ROC-AUC, is easier to explain (which matters for a tool like COMPAS) and varies a bit less between folds (std 0.013 vs 0.016), even though the `VoteSelector` trains three extra models in every fold.

### Week 9: Beyond COMPAS (option A, Adult income)

**How to run it.** `python main.py config_adult.yaml` runs the Adult pipeline: cleaning, nested CV with tuning and feature selection, the refit, and the predictions for `data/adult_new.csv` in `predictions/adult_new_predictions.csv` (2,000 rows in, 2,000 rows out, saved by `id`). `python main.py` with no argument still runs COMPAS exactly as before: the untuned XGBoost with selection gives the same 0.721 ± 0.013 ROC-AUC as last week. Each problem has its own results folder and scoreboard (`results/` and `results_adult/`).

**What broke, why, and how I fixed it.**

| What broke | Why | Fix |
|---|---|---|
| `main.py` could only run COMPAS | the path `config.yaml` was fixed in the code | the config file is a command-line argument, default `config.yaml` |
| Adult's `?` stayed as a category called `"?"` | placeholder tokens were only cleaned in `numeric_text_columns` and in the columns listed under `canonical_categories` (COMPAS's `sex`, `race`, `c_charge_degree`, `score_text`); any other text column was skipped without an error | new `diagnostics.placeholder_columns` in the config; after cleaning, `workclass`, `occupation` and `native_country` have 379, 381 and 86 missing values and no `"?"` left |
| the fairness report crashed (no `score_text`) | `split_features_target()` and `fairness_report()` always looked for COMPAS's own score | the score to compare against is optional, in the config (`data.benchmark`); COMPAS sets it, Adult doesn't |
| COMPAS's rule `age: {min: 18}` | a COMPAS-only rule | Adult's own rules (`age` 17 to 90, `hours_per_week` 1 to 99, capital gains and losses ≥ 0), so the 74 people aged 17 stay |
| no way to predict new people | the pipeline only evaluated and refit | new `src/predict.py`: same cleaning (no de-duplication), same feature columns, the refit pipeline's probabilities and a 0/1 prediction at 0.5 |

**Data decisions.** `sex` is the audited attribute (never a feature) and `race` is kept out of the features too, the same choice as for race in COMPAS. `fnlwgt` is dropped because it is a census sampling weight, not something about the person, and `education` is dropped because it repeats `education_num`. `workclass` and `occupation` get a missingness flag, because the same people are missing in both and they earn more than 50K about half as often. The 25 undocumented `v` columns all go in, so feature selection decides.

**Results** (XGBoost, 5-fold CV on the 4,800 development rows; nested CV when tuned):

| Run | ROC-AUC | Accuracy | F1 | Features kept |
|---|---|---|---|---|
| Target | ≥ 0.90 | ≥ 0.855 | ≥ 0.66 | |
| Untuned, selection on | 0.913 ± 0.016 | 0.864 | 0.686 | 8 of 37 |
| Tuned, selection off | 0.907 ± 0.015 | 0.859 | 0.667 | all 37 |
| Tuned, selection on (`config_adult.yaml`) | 0.908 ± 0.014 | 0.857 | 0.672 | 8 of 37 |

Untuned without selection scores 0.905, with a train-validation gap of +0.071 (+0.026 with selection). Corrected paired t-test on the same folds: tuned with vs without selection +0.0006 (p = 0.71); untuned vs tuned, both with selection, +0.0053 for the untuned model, 5 of 5 folds (p = 0.09). The features kept are `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`, `marital_status`, `occupation` and `relationship`: none of the 25 `v` columns and neither missingness flag. False positive rate by sex (tuned, selection on): 0.03 for women and 0.09 for men.

The hardest assumption to find was the placeholder cleaning, because it didn't break anything: the missing `score_text` crashed straight away, but the `?` values would have gone into the model as a real category without any error, and I only saw it by checking the `value_counts` after cleaning. All three runs reach the target scores, and what got there was mostly the cleaning and the feature choices (placeholders turned into missing values with flags, `fnlwgt` and `education` out) plus a boosting model, not the tuning. The `v` columns were noise: without selection the untuned model overfits more (gap +0.071) and scores lower, and selection or tuning fixes that, which is the same lesson as the noise columns in the week 8 notebook. Tuning didn't help here (the untuned model is better in all 5 folds, p = 0.09), because the default XGBoost settings already suit this data, but I kept tuning on in `config_adult.yaml` so the score I report is the honest nested estimate, and it still reaches the targets. The model flags men who earn less than 50K about three times as often as women, even though `sex` is not a feature, probably through `relationship` and `marital_status` (husband and wife), so leaving a sensitive attribute out doesn't stop the model from using it indirectly.

### Week 10: missing values and predicting new people

**Imputer runs.** COMPAS, XGBoost with feature selection, tuning off, the same 5 folds for every run; only `preprocessing.imputation.numeric_strategy` changes.

| Numeric imputer | ROC-AUC | vs median: mean diff | Folds won | p | Run time |
|---|---|---|---|---|---|
| `median` | 0.721 ± 0.013 | | | | 1 s |
| `iterative` (MICE) | 0.721 ± 0.014 | +0.0001 | 2/5 | 0.95 | 3 s |
| `random_forest` (missForest) | 0.721 ± 0.013 | +0.0002 | 2/5 | 0.88 | 17 s |
| `knn` | 0.720 ± 0.014 | -0.0007 | 2/5 | 0.82 | 4 s |

The four imputers give the same score: none of them beats the median in more than 2 of 5 folds, and every p-value is above 0.8. I keep `median`, because it scores the same, it is the fastest and the simplest to explain, and the model-based ones have nothing extra to work with here: they only see the five numeric columns, which say very little about each other, so their guesses end up close to the median anyway (the notebook shows this with hidden values). On top of that, the columns where the gap itself matters (`priors_count`, `c_charge_degree`) already have a `_was_missing` flag, and `random_forest` was the slowest by far and gave convergence warnings.

**Predicting new people.** After every run, `main.py` saves the whole fitted pipeline to `models/model.joblib`. Then:

```bash
python predict.py data/compas_new_people.csv predictions.csv
```

It cleans the file with the same rules as training, without removing duplicates, and writes one row per input row: `id`, `probability` (of reoffending) and `prediction` (1 if the probability is at least 0.5). The check gives 20 rows in and 20 rows out: the `?` in `priors_count` and the missing age are filled by the saved imputer, the unseen charge degree `"X"` doesn't crash the encoder, and the same person entered twice gets the same prediction twice. I added a `--config` option (default `config.yaml`), so the Adult model, saved to its own `models/model_adult.joblib`, can be used the same way: `python predict.py data/adult_new.csv predictions_adult.csv --config config_adult.yaml` gives 2,000 rows.

### Week 11: anomaly scores

**Runs.** COMPAS, untuned XGBoost, the same 5 folds for every run; only `anomaly.method` changes (and `n_neighbors` in the last two LOF runs). Every config is in `experiments/week11/`, e.g. `python main.py experiments/week11/sel_off_lof_k60.yaml`; they write to their own scoreboard, `results/runs_w11.csv`. Corrected paired t-test against `none` with the same selection setting.

| Feature selection | `anomaly.method` | ROC-AUC | vs none: mean diff | Folds won | p |
|---|---|---|---|---|---|
| on (`min_votes 2`) | `none` | 0.721 ± 0.013 | | | |
| on | `isolation_forest` | 0.714 ± 0.013 | -0.0069 | 1/5 | 0.27 |
| on | `lof` (`n_neighbors` 20) | 0.715 ± 0.017 | -0.0059 | 1/5 | 0.21 |
| off | `none` | 0.724 ± 0.017 | | | |
| off | `isolation_forest` | 0.720 ± 0.015 | -0.0036 | 1/5 | 0.29 |
| off | `lof` (`n_neighbors` 20) | 0.717 ± 0.017 | -0.0067 | 0/5 | 0.004 |
| off | `lof` (`n_neighbors` 60) | 0.722 ± 0.015 | -0.0023 | 2/5 | 0.70 |
| off | `lof` (`n_neighbors` 100) | 0.722 ± 0.019 | -0.0015 | 1/5 | 0.53 |

**Who gets flagged.** I added `anomaly_report()` to `src/evaluate.py`: when an anomaly method is on, the run report now shows the score distribution on the rows the final model was fitted on, the reoffending rate of the most unusual 5% against the rest, and the 5 most unusual people with their original values.

- Isolation Forest: median score 0.42, 95th percentile 0.56, maximum 0.73, so most people sit below the 0.5 that the theory calls ordinary. The most unusual 5% reoffend more often (0.58 against 0.44), and the top rows are people with long histories: a 37-year-old with 23 priors and 14 juvenile offences, a 34-year-old with 21 priors. These are rare combinations, but they are real people, and the model already sees `priors_count` and the juvenile counts.
- LOF with the default `n_neighbors` 20: the score explodes (maximum 14.3, against a median of 1.02), and the top rows are ordinary people, e.g. two identical 21-year-olds with 1 prior and a misdemeanour. The cause is the warning in the config: in the development set the largest group of identical people has 48 rows (the next two have 35), so with 20 neighbours a point's whole neighbourhood can sit at distance 0 and the density ratio blows up. With 60 neighbours (more than 48) the maximum drops to 9.0, the most unusual 5% reoffend at 0.65 against 0.44, and the score loss is no longer significant (p = 0.70).

**Decision.** I keep `anomaly.method: none`. No anomaly setting beats the model without it in more than 2 of 5 folds, and LOF with 20 neighbours is significantly worse (p = 0.004). The score adds nothing because what makes a COMPAS row unusual is an extreme count of prior or juvenile offences, and a boosted tree can already split on those values directly; with selection on, the `VoteSelector` keeps only `age` and `priors_count` in the final model, so `anomaly_score` is dropped anyway. The anomaly score is still useful as a check, not as a feature: it finds the extreme histories worth looking at, and the LOF run showed that `n_neighbors` must be larger than the largest group of identical rows (here 48), otherwise the method flags duplicates instead of anomalies. None of these people are removed, for the same reason as in the README: a deployed model can't delete a person.

### Week 12: data with dates (Beijing PM2.5)

COMPAS has no dates, so I added time-aware evaluation to the pipeline and tested it on the data from the week 12 notebook: one row per day in Beijing (2010-2014), and the target is whether any of the next 7 days will be unhealthy (daily mean PM2.5 above 150). `python data/build_beijing_daily.py` builds the daily file from the hourly readings, then `python main.py config_beijing.yaml`.

**What changed in the code.**

| Change | Where |
|---|---|
| `DateSplits`: time-ordered folds on dates. Each fold trains only on days before its validation block, minus a gap in days, and it works on subsets too, so the inner folds of nested CV are time-ordered as well | `src/splits.py` |
| `time_dev_test_split`: the locked test set is the most recent 20% of days, with the same gap before it | `src/splits.py` |
| New config keys: `data.date_column`, `cv.type: time`, `cv.gap_days`, `test_set.type: time`; the run prints the kind of CV and the scoreboard saves it (`cv` column) | `main.py` |
| The first time block is never validated, so out-of-fold predictions start as NaN and the reports skip those rows | `src/evaluate.py`, `src/tuning.py` |
| `sensitive_attr` is optional (this data has no group to audit) and the date column is never a feature | `src/preprocessing.py`, `main.py` |

COMPAS runs exactly as before: `experiments/week11/sel_off_none.yaml` still gives 0.724.

**Honest setup.** Development set: 1 Jan 2010 to 18 Dec 2013 (1,448 days); test set: 26 Dec 2013 to 24 Dec 2014 (364 days, locked); the 7 days in between are dropped, because their labels look into the test period. 5 folds of about 8 months each; the first fold trains on 235 days and the last on 1,200. Features are the day's weather and PM2.5, the wind direction, and `pm25_prev7`, the mean of the 7 days *before* today (`shift(1).rolling(7)`).

**What each leak is worth.** ROC-AUC, mean ± std over the 5 folds; every config is in `experiments/week12/`.

| Evaluation | Logistic regression | XGBoost |
|---|---|---|
| Time-ordered, 7-day gap (honest) | 0.612 ± 0.069 | 0.586 ± 0.075 |
| Time-ordered, no gap | 0.608 ± 0.071 | 0.592 ± 0.085 |
| Shuffled stratified 5-fold | 0.676 ± 0.038 | 0.697 ± 0.039 |
| Honest folds + centred 7-day window (3 days after today) | 0.742 ± 0.054 | 0.686 ± 0.078 |

The centred window is the biggest leak: +0.130 for logistic regression, because it averages three future days, which are part of the label. Shuffling the folds adds +0.064 and +0.111, and it also flips the ranking: shuffled CV says XGBoost is better, honest CV says logistic regression is (0.612 vs 0.586, 3 of 5 folds, p = 0.50). Neighbouring days are almost copies, so with shuffled folds XGBoost is scored on days it has nearly seen. Its train-validation gap of +0.40 on the honest folds shows how much it memorises. The 7-day gap barely matters here (7 rows per fold); with a 90-day horizon it would remove 90 days of training rows per fold.

**Month as a feature.** Logistic regression with `month`: 0.704 with shuffled folds (+0.028), but 0.577 with honest folds (-0.035, 4 of 5 folds, p = 0.61), and the train-validation gap goes from +0.065 to +0.188. With 8-month blocks, the months in a validation block were only seen in earlier years, so the model learns one year's seasonal pattern and it doesn't repeat. The difference isn't significant, but month only looks useful when the evaluation leaks, so I left it out.

**Decision.** `config_beijing.yaml` uses logistic regression without `month`: 0.612 ± 0.069 on the honest folds. It's a low score, but it's the one that would hold in production: predicting a bad week from today's weather is hard. The shuffled 0.70 is a number this model would never reach in real use. For any data with dates, the pipeline now only needs `date_column`, `cv.type: time` and `gap_days` set to the label's horizon.
