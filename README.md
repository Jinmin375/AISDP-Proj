# Predictive Maintenance Pipeline

A machine-learning pipeline that predicts whether a machine needs maintenance (`maintenance_required`) from sensor readings, so the maintenance team can be alerted before a machine fails during a production run.

## 1. Group

**Group name:** [GROUP NAME]

| Member | Role |
|---|---|
| [MEMBER 1] | [e.g. preprocessing] |
| [MEMBER 2] | [e.g. Model 1] |
| [MEMBER 3] | [e.g. Model 2] |
| [MEMBER 4] | [e.g. Model 3] |

## 2. Who wrote which `.py` file

| File | Written by | What it does |
|---|---|---|
| `src/preprocessing.py` | [NAME] | Loads the raw data, cleans it, and provides `FeatureEngineer` (the shared feature step used by models 2 and 3) |
| `src/machine_learning_1/machine_learning_1.py` | [NAME] | Model 1: HistGradientBoosting tuned with Optuna |
| `src/machine_learning_2/machine_learning_2.py` | [NAME] | Model 2: Random Forest tuned with random search |
| `src/machine_learning_3/machine_learning_3.py` | [NAME] | Model 3: Decision Tree tuned with grid search, also exported to PyTorch |
| `src/code_assistant.py` | [NAME] | Optional AI chatbot and code autocomplete used from the EDA notebook |

## 3. Project structure

```
.
├── config.yaml              # every setting: data paths, thresholds, tuning grids (one section per model)
├── run.sh                   # runs the whole pipeline in Docker
├── compose.yaml             # Docker services: preprocessing, eda, machine_learning_1/2/3
├── eda.ipynb                # exploratory data analysis
├── requirements.txt         # packages for the EDA notebook
├── requirements1/2/3.txt    # packages for each model
├── data/
│   ├── proj_machine_readings.csv     # raw data
│   └── clean_machine_readings.csv    # written by preprocessing
├── src/
│   ├── preprocessing.py
│   ├── preprocessing.Dockerfile
│   ├── code_assistant.py
│   └── machine_learning_1|2|3/       # one script and one Dockerfile per model
├── saved_model/             # models 2 and 3: model files, metrics, tuning tables, charts
└── outputs/                 # model 1: model file, metrics, Optuna trials, charts
```

All settings live in `config.yaml`, so hyperparameters, thresholds and the search grids can be changed without editing code. Each model has its own section, so teammates' edits do not clash.

## 4. How to run the pipeline

### Option A: everything in Docker (recommended)

Requirements: **Docker Desktop** (running) and **bash** (Mac/Linux, or Git Bash / WSL on Windows).

```bash
bash run.sh
```

The script runs these steps in order:

1. `preprocessing` cleans the raw data and writes `data/clean_machine_readings.csv`. If this fails, the script stops, because every model needs the cleaned data.
2. `eda` starts JupyterLab in the background at http://localhost:8888.
3. `machine_learning_1`, `machine_learning_2` and `machine_learning_3` run one after the other. One failing model does not stop the others, and the script lists any failures at the end.

Results are written to `saved_model/` and `outputs/` on your computer. Model 1 takes about 5 minutes (30 Optuna trials), model 2 about 1 minute.

To run a single step:

```bash
docker compose run --build --rm preprocessing
docker compose run --build --rm machine_learning_3
```

If `bash run.sh` fails with `$'\r': command not found`, the file has Windows line endings. The repo's `.gitattributes` prevents this; to fix a local copy run `sed -i 's/\r$//' run.sh`.

### Option B: without Docker

Use Python 3.11 or newer, from the project folder:

```bash
pip install -r requirements2.txt         # use requirements1.txt / requirements3.txt for the other models
python src/preprocessing.py --config config.yaml
python src/machine_learning_1/machine_learning_1.py
python src/machine_learning_2/machine_learning_2.py          # add --no-tune to skip tuning
python src/machine_learning_3/machine_learning_3.py
```

Run preprocessing first. Model 3 needs `torch` (listed in `requirements3.txt`) only for the optional `.pt` export (`export_pt` in `config.yaml`).

## 5. How to start the Docker development environment

The EDA notebook runs in a JupyterLab container:

```bash
docker compose up --build eda
```

Then open http://localhost:8888 (no token or password; the port is only reachable from your own computer). `eda.ipynb` and `data/` are mounted into the container, so changes to the notebook are saved on your computer. Stop it with `docker compose down`.

To work on a model, `docker compose run --build --rm machine_learning_N` rebuilds the image from the current code and config, so rebuild after every change to `config.yaml`.

### Optional: AI code assistant

`src/code_assistant.py` adds a chatbot and code autocomplete to the notebook (section 1.1 of `eda.ipynb`). It is optional: without it, the notebook still runs and the helpers say the assistant is not set up. It needs the extra packages `requests` and `pyyaml`, and it only works when the notebook is run on your own computer (the Docker EDA container does not include `src/`).

Create `assistant_config.yaml` in the project root (the file is in `.gitignore`, so your key is never pushed):

```yaml
endpoint: https://api.groq.com/openai/v1/chat/completions   # any OpenAI-compatible chat endpoint
model: openai/gpt-oss-20b
api_key: PUT-YOUR-API-KEY-HERE
reasoning_effort: low       # only for reasoning models
chat_max_tokens: 1500
complete_max_tokens: 600
```

## 6. Summary of key findings of the EDA

The data has 100,000 readings from 50 machines, one reading per minute from 1 Jan to 11 Mar 2025. Full details and charts are in `eda.ipynb`.

**Data quality**
- No duplicate rows.
- `temperature` is **14% missing, completely at random**: the rate is the same across the target, machines, machine status and time (chi-square p = 0.31). Rows are kept and the gaps are filled.
- **6.7% of `vibration` values are negative**, which is physically impossible. Their absolute values follow the same distribution as the positive readings, so this is a sign error, fixed with `abs()`.
- Outliers in temperature and vibration are real overheating and vibration events linked to maintenance, so they are kept.

**Target**
- `maintenance_required` is **imbalanced: about 80% No and 20% Yes**, so accuracy is misleading.

**What drives the target**
- Only **temperature, vibration and `predicted_remaining_life`** relate to the target, and they act as **thresholds**, not straight lines. Above 90 °C or above 80 mm/s, maintenance is required every time.
- `humidity`, `pressure` and `energy_consumption` show no relationship with the target.
- The sensors are uncorrelated with each other. `machine_id`, time of day and trend have no effect, and consecutive readings are independent, so no time or lag features are built.

**Leakage**
- The target is exactly `anomaly_flag OR machine_status == 2 OR predicted_remaining_life < 20` on every row. `anomaly_flag` is itself a threshold rule, `downtime_risk` duplicates it, and `failure_type` only exists once a machine has failed. A model that reads these columns looks near perfect (F1 about 0.98) without predicting anything.
- **Machines already in failure** (`machine_status == 2`) are 10,057 rows (10.1%), all of them positive and **51% of all positive rows**. Their sensor readings look normal, so no sensor-based model can find them.

## 7. Engineered features and why

The data cleaning and feature steps are in `src/preprocessing.py` and are shared by the models. Every step comes from an EDA finding.

| Step | What it does | Why (EDA evidence) |
|---|---|---|
| `vibration = abs(vibration)` | Removes the sign | Negative values are a sign error (6.7% of rows) |
| Remove failed machines | Drops rows with `machine_status == 2` before training; a one-line rule (`predict_failed_rule`) says these always need maintenance | They are always positive but look normal on every sensor, so the model cannot learn them and they would only blur the results |
| Keep only the 5 sensors | Drops `timestamp`, `machine_id`, `machine_status`, `anomaly_flag`, `failure_type`, `downtime_risk`, `predicted_remaining_life` | Derived columns leak the target (see section 6); `machine_id` and time have no effect. `predicted_remaining_life` is an estimate from another system, not a live reading, and the target is partly defined from it |
| Fill missing temperature with the median | `FeatureEngineer.fit` learns the median on the **training rows only** | Missingness is random, so the median is safe, and learning it from training data only prevents leakage into the test set |
| `temp_missing` | 1 if temperature was missing | Records which values were filled in. A missing temperature can hide a hot reading |
| `temp_over_90` | 1 if temperature > 90 °C | Maintenance is always required above 90 °C |
| `vibration_over_80` | 1 if vibration > 80 mm/s | Same step pattern at 80 mm/s |

Notes:
- The flags are built **before** the temperature is filled, so a missing value never counts as "too hot".
- The two thresholds (90 and 80) are read from `config.yaml` (`preprocessing.thresholds`), not hard-coded.
- Models 2 and 3 run `FeatureEngineer` inside a scikit-learn `Pipeline`, so the fill value is learned again inside every cross-validation fold. Model 1 skips it: HistGradientBoosting handles missing values by itself, and as a tree-based model it finds the thresholds on its own.
- Trees can learn thresholds without help, so the flags mainly make the models easier to explain.

## 8. Choice of models and tuning

All three models are tree-based because the EDA showed that the target follows simple thresholds, which is what trees learn. They also need no feature scaling and are not affected by the outliers found in the EDA. All three use the same 80/20 stratified split with the same seed (42), so they are tested on the same 17,989 rows and the results can be compared fairly. The test rows are never used for training or tuning.

| | Model 1 | Model 2 | Model 3 |
|---|---|---|---|
| Model | HistGradientBoosting | Random Forest | Decision Tree |
| Why | Strong on tabular data, handles missing values itself, sensitive to subtle patterns | Many trees voting: more stable and less prone to overfitting than one tree | One tree: the rules are easy to read and explain |
| Tuning method | Optuna, 30 trials | Random search, 15 of 324 combinations | Grid search, all 12 combinations |
| Cross-validation | 5-fold stratified | 3-fold stratified, then 5-fold repeated twice to check stability | 5-fold stratified |
| Tuned settings | learning rate, iterations, leaves, depth, leaf size, L2 penalty, class weight, **decision threshold** | trees, depth, leaf size, features per split, class weight | depth (4, 5, 6), leaf size, criterion |
| Tuning goal | Recall, with a penalty when precision falls below 0.90 | F1 | F1 |

**Why these tuning methods**
- **Grid search** for the Decision Tree: the space is tiny (12 combinations) and a tree trains in seconds, so trying every combination is cheap and complete. Limiting the depth to 4 to 6 keeps the tree small enough to read and prevents overfitting.
- **Random search** for the Random Forest: the full grid is 324 combinations and a forest is slower to train. Random search finds good settings with far fewer runs, and repeated cross-validation then shows the chosen settings give the same result on different splits.
- **Optuna** for HistGradientBoosting: it has the most hyperparameters, so a guided search over ranges beats a grid. It also tunes the decision threshold. Recall alone is easy to game (flagging every row gives recall 1.0), so the goal is recall while keeping precision above a floor.
- **Stratified cross-validation** everywhere keeps the class ratio the same in every fold. Tuning uses only the training rows.
- Model 1 also checks for bias and variance by comparing training recall with cross-validation recall (0.772 vs 0.744: a good fit).

**Results on the held-out test set (17,989 rows, 1,928 of them positive)**

| Model | Recall | Precision | F1 | PR-AUC | Missed | False alarms |
|---|---|---|---|---|---|---|
| 1. HistGradientBoosting (threshold 0.55) | 0.755 | 0.940 | 0.837 | 0.842 | 473 | 93 |
| 2. Random Forest | 0.752 | 1.000 | 0.858 | 0.842 | 479 | 0 |
| 3. Decision Tree | 0.752 | 1.000 | 0.858 | not reported | 479 | 0 |

- The three models land at almost the same recall, which suggests a ceiling set by the data. In the missed cases, about 40% have a missing temperature and the rest look normal on every sensor, so there is nothing for any model to detect.
- Model 1 catches 6 more failures than the others, at the cost of 93 false alarms. Models 2 and 3 raise no false alarms.
- Because the failed machines are handled by a rule that always flags them, the recall over the whole fleet is higher than the figures above. Counting that rule, it is roughly 0.88 (an estimate from the row counts, not a measured value).
- The Decision Tree's learned rules are in `saved_model/decision_tree_rules.txt`; the first splits are temperature above 90 and vibration above 80.

**Which features matter most**

| Feature | Decision Tree (share of splits) | Random Forest (permutation, test set) | HistGradientBoosting (permutation, validation split) |
|---|---|---|---|
| temperature | 0.658 | 0.561 | 0.681 |
| vibration | 0.311 | 0.218 | 0.171 |
| temp_missing | 0.030 | not measured | not used |
| humidity, pressure, energy_consumption | 0.001 or less | 0.000 | about 0 |

The three columns use different measures, so compare the ranking, not the numbers. Temperature and vibration carry nearly all of the signal in every model, which matches the EDA. The tree's split importances also give the flags `temp_over_90` and `vibration_over_80` zero weight, because the tree finds the 90 and 80 thresholds itself.

## 9. Choice of metrics

The goal is an alert system that **minimises unscheduled downtime**.

- **Recall (most important).** A missed alert (false negative) means an unplanned breakdown in the middle of a production run, which is the cost the company wants to avoid. Recall measures how many of the machines that needed maintenance we caught.
- **Precision.** Too many false alarms waste maintenance time and make the team ignore the alerts. Precision keeps recall honest, because flagging every machine would give recall 1.0 and be useless. Model 1's tuning therefore uses a precision floor.
- **F1.** One number that balances recall and precision, used to pick the best settings for models 2 and 3.
- **PR-AUC.** Summarises the precision/recall trade-off over all thresholds, and is more informative than ROC-AUC when the positive class is the minority. Models 1 and 2 report it.
- **Not accuracy.** With about 80% negatives (89% after the failed machines are removed), a model that always says "no maintenance" would score high accuracy and catch nothing.
- **Stratified splits and folds** keep the minority class represented everywhere.
