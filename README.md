# Predictive Maintenance Pipeline

A machine-learning pipeline that predicts whether a machine needs maintenance (`maintenance_required`) from sensor readings, so the maintenance team can be alerted before a machine fails during a production run.

**Final decision: we use the Decision Tree (Model 3) as our best model.** The reasons are in [section 11](#11-final-decision-the-decision-tree-is-our-best-model).

## 1. Group

**Group name: 4.0gpa**

| Member | Role | What they did |
|---|---|---|
| Daksh Bhansali | Pipeline & Model 1 lead | Wrote Model 1 (HistGradientBoosting tuned with Optuna), including the time split, the failed-machine rule and the bias/variance check. Built the first version of the preprocessing, the Docker setup (`compose.yaml`, the Dockerfiles, `run.sh`), the EDA container and the first draft of the prediction script. |
| Jin Min | EDA & Model 2 lead | Added the dataset and wrote the exploratory data analysis (`eda.ipynb`): data quality, thresholds, leakage, time and correlation findings. Wrote Model 2 (Random Forest tuned with random search). Added `.gitattributes` so `run.sh` keeps Linux line endings. |
| Matthew Tan | Config, preprocessing & Model 3 lead | Set up `config.yaml` and the shared `src/preprocessing.py` (cleaning and `FeatureEngineer`). Wrote Model 3 (Decision Tree tuned with grid search, exported to PyTorch), the prediction script `src/prediction/predict.py`, and the AI code assistant. Reviewed code quality and comments across the project. |

All three members reviewed and edited the shared files (`config.yaml`, `preprocessing.py`, the EDA), so the roles above show who led each part.

## 2. Who wrote which `.py` file

| File | Written by | What it does |
|---|---|---|
| `src/preprocessing.py` | Matthew Tan, Daksh Bhansali | Shared cleaning and feature code used by every model |
| `src/machine_learning_1/machine_learning_1.py` | Daksh Bhansali | Model 1: HistGradientBoosting tuned with Optuna |
| `src/machine_learning_2/machine_learning_2.py` | Jin Min | Model 2: Random Forest tuned with random search |
| `src/machine_learning_3/machine_learning_3.py` | Matthew Tan | Model 3: Decision Tree tuned with grid search, also exported to PyTorch |
| `src/prediction/predict.py` | Matthew Tan, Daksh Bhansali | Scores new readings with the saved Decision Tree |
| `src/code_assistant.py` | Matthew Tan | Optional AI chatbot and autocomplete for the EDA notebook |

## 3. Project structure

```
.
├── config.yaml              # every setting: data paths, thresholds, tuning grids (one section per model)
├── run.sh                   # runs the whole pipeline in Docker
├── compose.yaml             # Docker services: preprocessing, eda, machine_learning_1/2/3, predict
├── eda.ipynb                # exploratory data analysis
├── requirements.txt         # packages for the EDA notebook
├── requirements1/2/3.txt    # packages for each model
├── data/
│   ├── proj_machine_readings.csv     # raw data
│   ├── clean_machine_readings.csv    # written by preprocessing
│   └── predict.csv                   # 200 new readings to score with the saved tree
├── src/
│   ├── preprocessing.py
│   ├── preprocessing.Dockerfile
│   ├── code_assistant.py
│   ├── machine_learning_1|2|3/       # one script and one Dockerfile per model
│   └── prediction/                   # predict.py and its Dockerfile
├── saved_model/             # models 2 and 3: model files, metrics, tuning tables, charts, tree rules
├── outputs/                 # model 1: model file, metrics, Optuna trials (file names end in _no_machine_id)
└── predictions/             # predictions.csv written by predict.py
```

All settings live in `config.yaml`, so hyperparameters, thresholds and the search grids can be changed without editing code. Each model has its own section, so teammates' edits do not clash.

## 4. How to run the pipeline

Requirements: **Docker Desktop** (running) and **bash** (Mac/Linux, or Git Bash / WSL on Windows).

```bash
bash run.sh
```

The script runs these steps in order:

1. `preprocessing` cleans the raw data and writes `data/clean_machine_readings.csv`. If this fails, the script stops, because every model needs the cleaned data.
2. `eda` starts JupyterLab in the background at http://localhost:8888.
3. `machine_learning_1`, `machine_learning_2` and `machine_learning_3` run one after the other. One failing model does not stop the others, and the script lists any failures at the end.
4. `predict` scores `data/predict.csv` with the Decision Tree saved by model 3 and writes `predictions/predictions.csv`. It is skipped if model 3 failed.

Results are written to `saved_model/`, `outputs/` and `predictions/` on your computer. Model 1 takes about 5 minutes (30 Optuna trials); Model 2 (Random Forest) takes several minutes on a 2-core machine, and Model 3 (Decision Tree) takes seconds.

Model 1 does not use `machine_id`, so its output files in `outputs/` end in `_no_machine_id`: `metrics_no_machine_id.json` (the Model 1 results in section 9), `best_params_no_machine_id.json`, `optuna_trials_no_machine_id.csv` and `model_hist_gradient_boosting_no_machine_id.joblib`.

To run a single step:

```bash
docker compose run --build --rm preprocessing
docker compose up --build -d eda
docker compose run --build --rm machine_learning_1
docker compose run --build --rm machine_learning_2
docker compose run --build --rm machine_learning_3
docker compose run --build --rm predict
```

If `bash run.sh` fails with `$'\r': command not found`, the file has Windows line endings. The repo's `.gitattributes` prevents this; to fix a local copy run `sed -i 's/\r$//' run.sh`.

## 5. How to start the Docker development environment

The EDA notebook runs in a JupyterLab container:

```bash
docker compose up --build eda
```

Then open http://localhost:8888 (no token or password; the port is only reachable from your own computer). `eda.ipynb` and `data/` are mounted into the container, so changes to the notebook are saved on your computer. Stop it with `docker compose down`.

To work on a model, `docker compose run --build --rm machine_learning_N` rebuilds the image from the current code and config, so rebuild after every change to `config.yaml`.

### Optional: AI code assistant

`src/code_assistant.py` adds a chatbot and code autocomplete to the notebook (section 1.1 of `eda.ipynb`).

Create `assistant_config.yaml` in the project root (the file is in `.gitignore`, so your key is never pushed):

```yaml
endpoint: # any OpenAI-compatible chat endpoint
model:
api_key:
reasoning_effort: low       # only for reasoning models
chat_max_tokens: 1500
complete_max_tokens: 600
```

## 6. Summary of key findings of the EDA

The data has 100,000 readings from 50 machines, one reading per minute for the whole factory from 1 Jan to 11 Mar 2025 (69 days). Each machine is read about every 50 minutes on average (median gap 35 minutes). Full details and charts are in `eda.ipynb`.

**Data quality**
- No duplicate rows or timestamps; the log has exactly one reading per minute.
- `temperature` is **14% missing, completely at random**: the rate is the same across the target, machines, machine status and time (chi-square p = 0.31). Rows are kept and the gaps are filled.
- **6.7% of `vibration` values are negative** on all 50 machines. Their absolute values follow the same distribution as the positive readings (KS test p = 0.58) and show the same maintenance rate, so this is a sign convention in the logger and `abs()` is the right fix.
- Outliers in temperature and vibration are real overheating and high-vibration events: more than half of them need maintenance (against 20% overall). They are exactly what the model must learn, so they are kept.

**Target**
- `maintenance_required` is **imbalanced: 19.7% Yes, 80.3% No** (about 284 positive readings a day), so accuracy is misleading. A model that always says "No" scores about 80% and catches nothing.

**What drives the target**
- Only **temperature, vibration and `predicted_remaining_life`** relate to the target, and they act as **thresholds** (step functions), not straight lines:
  - Above **90 °C**, maintenance is required 100% of the time (about 14% below).
  - Above **80 mm/s** of vibration, maintenance is required 100% of the time (about 18% below).
  - `predicted_remaining_life` below 20 h always needs maintenance, but it is an estimate produced by another system, not a live sensor, so it is not used as an input.
- That is why linear correlation looks weak (temperature 0.28, vibration 0.11) and why tree models fit this data well.
- `humidity`, `pressure` and `energy_consumption` are flat across their range and show no relationship with the target (mutual information about 0).
- The sensors are uncorrelated with each other (|r| < 0.01), so there is nothing to drop for multicollinearity.

**Time and machines**
- The fleet is steady over the 10 weeks: no drift, trend or daily cycle, and about 284 positive readings every day.
- Consecutive readings of one machine are independent (lag-1 autocorrelation about 0 for every column, largest cross-correlation 0.006), and the maintenance rate is flat by hour, weekday and machine. So **no time, lag, rolling-window or machine features** are built, and `machine_id` is not given to the models.
- We still **split by time** (train on the first 80%, test on the last 20%), because a deployed model always predicts the future. This is the honest design even though the data is steady.

**Leakage**
- The target is exactly `anomaly_flag OR machine_status == 2 OR predicted_remaining_life < 20` on every row. `anomaly_flag` is itself a sensor-based rule, `downtime_risk` duplicates it (r = 1.0), and `failure_type` only has a failure value once a machine has already failed. A model that reads these columns looks near perfect without predicting anything, so they are never used as inputs.

**Why each positive reading is positive (the waterfall)**

| Reason | Share of positive readings |
|---|---|
| Machine already failed (`machine_status == 2`) | 51.1% (10,057 rows, 10.1% of all rows) |
| Sensor alarm (> 90 °C or > 80 mm/s) | 36.3% (100% precise) |
| Low remaining life only (< 20 h) | 10.1% |
| Hidden: the temperature reading is missing | 2.5% |

- **Machines already in failure look healthy on every sensor**: their average temperature, vibration, pressure and energy match those of running machines. The five sensors therefore cannot warn about them in advance. This is the central modelling challenge, and it is the reason for the `machine_status` decision in section 8.
- The live sensors cover at most about 87% of maintenance readings, and only when machine status is known. The simple rule "temperature > 90 OR vibration > 80 OR status = 2" already catches about 87% of positives with no false alarms. This is the baseline a model has to justify itself against.
- 99.3% of the anomalies that the sensor rule misses have a missing temperature: a dropped reading can hide a real overheating event.

**Real-world notes for the maintenance team**
- Sensor alarms (about 115 a day) are 100% precise and can page someone immediately. Status-2 readings are "machine is down" notices and fit a dashboard. Alerts should be debounced to one work order per machine per shift, because most alert streaks are a single reading.
- For earlier warning of failures the business would need additional data (for example current draw, bearing acoustics, oil analysis or a maintenance log).
- Worth fixing at the source: the sign convention of the vibration logger and the temperature dropouts, which hide about 2.5% of maintenance cases.

## 7. The data pipeline and engineered features, and why

The cleaning and feature steps are in `src/preprocessing.py` and are shared by the models. Every step comes from an EDA finding.

### What the code does

| Function / class | What it does |
|---|---|
| `load_config`, `load_data` | Read `config.yaml` and the raw CSV (with a clear error if the file is missing) |
| `clean_data` | Takes `abs()` of vibration, keeps only `timestamp`, `machine_id`, the 5 sensors, `machine_status` and the target, and sorts by time. **No row is removed**, and missing temperatures are **not** filled here |
| `split_failed_machines` | Separates rows with `machine_status == 2` from the rest |
| `predict_failed_rule` | The one-line rule for failed machines: always maintenance |
| `FeatureEngineer` | A scikit-learn transformer. `fit()` learns the temperature fill value from the **training rows only**; `transform()` builds the flags and fills the gaps |

Run on its own, `python src/preprocessing.py` writes `data/clean_machine_readings.csv`.

### Steps and their evidence

| Step | What it does | Why (EDA evidence) |
|---|---|---|
| `vibration = abs(vibration)` | Removes the sign | Negative values are a sign convention (6.7% of rows) with identical distribution |
| Drop leaky and uninformative columns | Removes `anomaly_flag`, `downtime_risk`, `failure_type`, `predicted_remaining_life`; also `timestamp` and `machine_id` as model inputs | The first four leak or restate the target. `machine_id` and time have no effect on it |
| Keep `machine_status` | Kept as a column; see section 8 | It is half of all positives and is known at prediction time |
| Fill missing temperature | `FeatureEngineer.fit` learns the fill value (the mean, set by `impute_strategy` in `config.yaml`) on the training rows only | Missingness is random, so a simple fill is safe. Learning it from training data only prevents leakage into the test set |
| `temp_missing` | 1 if temperature was missing | Records which values were filled in, because a missing temperature can hide a hot reading |
| `temp_over_90` | 1 if temperature > 90 °C | Maintenance is always required above 90 °C |
| `vibration_over_80` | 1 if vibration > 80 mm/s | Same step pattern at 80 mm/s |

Notes:
- The flags are built **before** the temperature is filled, so a missing value never counts as "too hot".
- The two thresholds (90 and 80) are read from `config.yaml` (`preprocessing.thresholds`), not hard-coded.
- Models 2 and 3 run `FeatureEngineer` inside a scikit-learn `Pipeline`, so the fill value is learned again inside every cross-validation fold. Model 1 applies `FeatureEngineer` by hand inside each fold of its Optuna search and once more for the final fit.
- Trees can learn thresholds without help, so the flags mainly make the models easier to explain.

## 8. Why we keep `machine_status`, and why the models also work without it

This was a deliberate decision, so we explain it in full.

**The problem.** Machines with `machine_status == 2` (already in failure) are 10.1% of rows and **51% of all positive rows**. Every one of them needs maintenance, but their sensor readings look normal, so no sensor-based model can recognise them. Left in the sensor-only data, they would be positives that look exactly like negatives, which blurs the results and drags down every score.

**Why we keep it.** `machine_status` is the machine's current state. It is known at the moment of prediction (unlike `anomaly_flag`, `downtime_risk` or `failure_type`, which describe the outcome), so using it does not leak the target. It also carries a simple business truth: a machine that has failed needs maintenance.

**How we use it: as a rule.** We do not ask the models to find a pattern in it. We use it so the models learn one fixed rule, *a machine that has failed requires maintenance*, and so that the sensors only have to explain the remaining readings:
- **Model 1** adds the rule after the model: any row with `machine_status == 2` gets probability 1.0.
- **Models 2 and 3** receive `machine_status` as a column and learn the rule themselves. In the Decision Tree it is the very first split (`machine_status > 1.5` → maintenance). See `saved_model/decision_tree_rules.txt`.

**It also works without it.** We did not want the results to depend on this column, so every model can be switched to a sensors-only mode:
- In `config.yaml`, set `hist_gradient_boosting.rule.tree_on_failed: false`, `decision_tree.tree_on_failed: false` or `random_forest.forest_on_failed: false`. The failed rows are then left out of training and testing, the models see only the 5 sensors, and the rule answers for the failed machines separately.
- `src/preprocessing.py` supports this with `split_failed_machines`, `predict_failed_rule`.
- `src/prediction/predict.py` also supports doing predictions on data with and without the `machine_status` column.
- This gives an honest score for what the sensors alone can do (section 9, "Sensors only").

**Why report both.** With the status rule the headline recall is about 0.87 for the whole fleet. Without it, recall on working machines is about 0.74. The difference is not a model improvement: it is the failed machines being recognised by the rule. Showing both numbers keeps the claim honest.

## 9. Choice of models, tuning and results

All three models are tree-based because the EDA showed that the target follows simple thresholds, which is exactly what trees learn. They also need no feature scaling and are not affected by the outliers found in the EDA. All three use the same **time split** (first 80% of the timeline trains, last 20% tests: 80,000 and 20,000 rows) and the same fixed decision threshold of 0.5 (`evaluation.threshold`), so they are tested on the same rows and compared fairly. The test rows are never used for training or tuning, and every cross-validation is time-ordered (`TimeSeriesSplit`: each fold tests on rows that come after the ones it trained on).

| | Model 1 | Model 2 | Model 3 |
|---|---|---|---|
| Model | HistGradientBoosting | Random Forest | Decision Tree |
| Inputs | 5 sensors + `machine_status` (no `machine_id`; `machine_status` is dropped when `rule.tree_on_failed` is `false`) | 5 sensors + `machine_status` + 3 flags | 5 sensors + `machine_status` + 3 flags |
| Why | Strong on tabular data and sensitive to subtle patterns | Many trees voting: more stable and less prone to overfitting than one tree | One tree: the rules are easy to read and explain |
| Tuning method | Optuna, 30 trials | Random search, 15 of 324 combinations | Grid search, all 12 combinations |
| Cross-validation | 5-fold, time-ordered | 3-fold, time-ordered | 5-fold, time-ordered |
| Tuned settings | learning rate, iterations, leaves, depth, leaf size, L2 penalty, class weight | trees, depth, leaf size, features per split, class weight | depth (4, 5, 6), leaf size, criterion |
| Tuning goal | Recall, with a penalty when precision falls below 0.90 | same | same |

**Why these tuning methods**
- **Grid search** for the Decision Tree: the space is tiny (12 combinations) and a tree trains in seconds, so trying every combination is cheap and complete. Limiting the depth to 4 to 6 keeps the tree small enough to read and prevents overfitting.
- **Random search** for the Random Forest: the full grid is 324 combinations and a forest is slower to train. Random search finds good settings with far fewer runs.
- **Optuna** for HistGradientBoosting: it has the most hyperparameters, so a guided search over ranges beats a grid.
- **The tuning goal** is recall minus a penalty when precision falls below 0.90. Recall alone is easy to game (flagging every row gives recall 1.0), so the goal is recall while keeping precision above a floor.
- **Bias/variance check** in every model: training recall is compared with cross-validation recall. A big gap means overfitting; low recall on both means underfitting.

### Results with `machine_status` (the main setup)

Held-out test set: the last 20,000 rows, 3,981 of them positive (the latest saved runs).

| Model | Recall | Precision | F1 | PR-AUC | Missed | False alarms | Train vs CV recall |
|---|---|---|---|---|---|---|---|
| 1. HistGradientBoosting | 0.869 | 1.000 | 0.930 | 0.921 | 520 | 0 | 0.875 vs 0.878 (good fit) |
| 2. Random Forest | 0.869 | 0.998 | 0.929 | not reported | 520 | 8 | 0.893 vs 0.875 (good fit) |
| **3. Decision Tree** | **0.870** | **1.000** | **0.930** | 0.919 | **519** | **0** | 0.875 vs 0.876 (good fit) |

Best settings found: Decision Tree: depth 5, gini, leaf size 1. Random Forest: 100 trees, depth 16, balanced class weight. HistGradientBoosting: learning rate 0.10, 72 iterations, 19 leaves, depth 2, leaf size 938, balanced class weight.

### Results with sensors only (no `machine_status`)

Failed machines are left out and the rule answers for them. Test set: 17,989 rows, 1,956 of them positive (measured by setting `tree_on_failed` / `forest_on_failed` to `false`).

| Model | Recall | Precision | F1 | Missed | False alarms | Train vs CV recall |
|---|---|---|---|---|---|---|
| 2. Random Forest | 0.739 | 0.931 | 0.824 | 511 | 108 | 0.801 vs 0.749 (overfits) |
| 3. Decision Tree | 0.735 | 0.998 | 0.846 | 519 | 3 | 0.746 vs 0.747 (good fit) |

The Random Forest with `machine_status` also scores 0.734 recall on the working machines only, which matches the sensors-only result. Model 1 can also run sensors-only (`hist_gradient_boosting.rule.tree_on_failed: false`), but that run is not reported here.

### What the results tell us

- **The three models land at almost the same recall (0.869 to 0.870)**, which points to a ceiling set by the information in the data, not by the model. The roughly 520 missed rows are mostly machines flagged only through remaining life, plus cases whose temperature reading is missing. Their other sensors look normal, so there is nothing for any model to detect.
- The sensors-only drop from 0.87 to 0.74 recall is exactly the failed machines that the sensors cannot see, as the EDA predicted.
- The Decision Tree and Model 1 both have **no false alarms** in the main setup, and the Random Forest raises 8 of them.
- Counting the failed-machine rule, the numbers in the first table already describe the whole fleet.

### Which features matter most

| Feature | Decision Tree (share of splits) | Random Forest (importance) |
|---|---|---|
| machine_status | 0.536 | 0.412 |
| temperature | 0.328 | 0.253 |
| vibration_over_80 / vibration | 0.133 / 0.000 | 0.004 / 0.182 |
| temp_missing | 0.003 | 0.015 |
| temp_over_90 | 0.000 | 0.101 |
| humidity, pressure, energy_consumption | 0.000 | 0.011 to 0.013 each |

The two columns use different measures, so compare the ranking, not the numbers. `machine_status`, temperature and vibration carry nearly all of the signal, which matches the EDA. A tree can split on either `vibration` or the `vibration_over_80` flag because they hold the same information, so the weight moves between them. In sensors-only mode the Decision Tree uses temperature (0.706) and vibration (0.286), and the three dead sensors get almost nothing.

## 10. Choice of metrics

The goal is an alert system that **minimises unscheduled downtime**.

- **Recall (most important).** A missed alert (false negative) means an unplanned breakdown in the middle of a production run, which is the cost the company wants to avoid. Recall measures how many of the machines that needed maintenance we caught.
- **Precision.** Too many false alarms waste maintenance time and make the team ignore the alerts. Precision keeps recall honest, because flagging every machine would give recall 1.0 and be useless. The tuning uses a precision floor of 0.90.
- **F1.** One number that balances recall and precision.
- **PR-AUC.** Summarises the precision/recall trade-off over all thresholds, and is more informative than ROC-AUC when the positive class is the minority. Models 1 and 3 report it.
- **Not accuracy.** With about 80% negatives, a model that always says "no maintenance" would score high accuracy and catch nothing.
- **Time-ordered splits and folds** make sure every score is measured on readings that come after the ones the model learned from.

## 11. Final decision: the Decision Tree is our best model

We chose the **Decision Tree (Model 3)** as our final model. The reasons:

1. **Best results.** It has the highest recall (0.870) and F1 (0.930) of the three on the same test rows, and, together with HistGradientBoosting, the highest precision (1.000, no false alarms). The gaps are tiny: HistGradientBoosting is within 0.001 on recall and F1 (520 missed against 519), and it has a slightly higher PR-AUC (0.921 against 0.919). The Random Forest raises 8 false alarms. A false alarm costs a technician's time, and the tree has none.
2. **Lowest cost.** It trains in seconds, and tuning is a 12-combination grid search. The Random Forest needs hundreds of trees and a random search, and Model 1 needs 30 Optuna trials with cross-validation (about 5 minutes). Predicting with a tree is a handful of comparisons per reading, so it needs almost no computing power or memory.
3. **Ease of use and explanation.** The whole model is a few if/else rules (`saved_model/decision_tree_rules.txt`) that a maintenance engineer can read and check: a failed machine needs maintenance, temperature above 90 °C needs maintenance, vibration above 80 mm/s needs maintenance. These are the same rules the EDA found, so the model can be explained to the maintenance team and to management without extra tools.
4. **Stable.** Training recall (0.875) and cross-validation recall (0.876) are almost identical, so it does not overfit. The Random Forest overfits in the sensors-only setup.
5. **Easy to deploy.** `machine_learning_3` exports the tree as arrays to `decision_tree.pt`, and `src/prediction/predict.py` runs it with plain numpy, without needing scikit-learn at prediction time. `data/predict.csv` shows it working on new readings.
6. **Nothing is lost by choosing the simpler model.** Because all three models reach the same recall, the extra complexity of a forest or boosting does not buy better results on this data.
