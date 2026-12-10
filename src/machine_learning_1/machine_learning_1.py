"""
Model 1: predict `maintenance_required` with a tuned gradient boosting model.

What the script does, in order:
  1. Load the clean data and put the rows in time order.
  2. Split by time: the first 80% of the timeline trains, the last 20% tests.
  3. Tune the model with Optuna. Every trial is scored with cross-validation on the training rows only.
  4. Train the final model, test it once on the test rows, and save the results.

One rule sits on top of the model: a machine that has already failed (machine_status == 2)
always needs maintenance, so its probability is set to 1.0.

All settings are in config.yaml. Run it from the project folder:

    python src/machine_learning_1/machine_learning_1.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit

# ----------------------------------------------------------------------------
# Settings (read from config.yaml)
# ----------------------------------------------------------------------------
with open("config.yaml", encoding="utf-8") as file:
    config = yaml.safe_load(file)

settings = config["hist_gradient_boosting"]

DATA_PATH = config["data"]["clean_path"]
TARGET = config["data"]["target"]
SENSORS = config["data"]["sensor_columns"]
THRESHOLD = config["evaluation"]["threshold"]                # flag a row at or above this probability
FAILED_VALUE = config["preprocessing"]["failed_status_value"]  # machine_status 2 = machine has failed

TEST_SIZE = settings["split"]["test_size"]
MODEL_SETTINGS = settings["model"]                           # fixed settings, not tuned
N_TRIALS = settings["optuna"]["n_trials"]
CV_FOLDS = settings["optuna"]["cv_folds"]
SEED = settings["optuna"]["seed"]
MIN_PRECISION = settings["optuna"]["objective"]["min_precision"]
PENALTY_WEIGHT = settings["optuna"]["objective"]["penalty_weight"]
MAX_GAP = settings["bias_variance"]["max_gap"]
MIN_RECALL = settings["bias_variance"]["min_recall"]
OUTPUT_DIR = Path(settings["output"]["output_dir"])

# Column names written by src/preprocessing.py
TIME_COLUMN = "timestamp"
MACHINE_COLUMN = "machine_id"
STATUS_COLUMN = "machine_status"
MODEL_COLUMNS = [MACHINE_COLUMN] + SENSORS + [STATUS_COLUMN]


# ----------------------------------------------------------------------------
# Step 1: load the data
# ----------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Read the clean CSV and return X (model columns) and y (0/1 target), in time order."""
    try:
        readings = pd.read_csv(DATA_PATH)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Data file '{DATA_PATH}' not found. Run from the project folder, "
            "after python src/preprocessing.py."
        ) from error

    # Put the rows in time order, so "the last 20%" really is the most recent data.
    readings = readings.sort_values([TIME_COLUMN, MACHINE_COLUMN]).reset_index(drop=True)

    # Treat the machine number as a name (category), not as a size.
    readings[MACHINE_COLUMN] = pd.Categorical(readings[MACHINE_COLUMN])

    X = readings[MODEL_COLUMNS]
    y = readings[TARGET].astype(int)
    print(f"Loaded {len(X)} rows. {100 * y.mean():.1f}% need maintenance.")
    return X, y


# ----------------------------------------------------------------------------
# Model and rule
# ----------------------------------------------------------------------------
def new_model(**tuned_params) -> HistGradientBoostingClassifier:
    """Create an untrained model from the fixed settings plus the tuned ones."""
    return HistGradientBoostingClassifier(**MODEL_SETTINGS, **tuned_params)


def predict_probability(model: HistGradientBoostingClassifier, X: pd.DataFrame) -> np.ndarray:
    """Return the chance of maintenance for each row. A failed machine always gets 1.0."""
    probability = model.predict_proba(X)[:, 1]
    already_failed = (X[STATUS_COLUMN] == FAILED_VALUE).to_numpy()
    probability[already_failed] = 1.0  # the rule
    return probability


def precision_and_recall(y_true: pd.Series, probability: np.ndarray) -> tuple[float, float]:
    """Flag rows at or above the threshold, then return precision and recall."""
    flagged = (probability >= THRESHOLD).astype(int)
    precision = precision_score(y_true, flagged, zero_division=0)
    recall = recall_score(y_true, flagged, zero_division=0)
    return precision, recall


# ----------------------------------------------------------------------------
# Step 2: tune with Optuna
# ----------------------------------------------------------------------------
def score_trial(trial: optuna.Trial, X_train: pd.DataFrame, y_train: pd.Series) -> float:
    """
    Score one set of hyper-parameters. Higher is better.

    Score = recall - PENALTY_WEIGHT * (how far precision is below MIN_PRECISION).
    Recall alone is useless, because flagging every machine gives a recall of 1.
    """
    # The values Optuna tries in this trial.
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 100, 300),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 64),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 200),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }

    # Time-ordered cross-validation: each fold trains on earlier rows and predicts later rows.
    # The first block of the timeline is only ever used for training, so it is not scored.
    probability = np.full(len(X_train), np.nan)
    for train_rows, valid_rows in TimeSeriesSplit(CV_FOLDS).split(X_train):
        model = new_model(**params).fit(X_train.iloc[train_rows], y_train.iloc[train_rows])
        probability[valid_rows] = predict_probability(model, X_train.iloc[valid_rows])

    scored = ~np.isnan(probability)
    precision, recall = precision_and_recall(y_train[scored], probability[scored])
    trial.set_user_attr("cv_recall", recall)  # used later by the bias/variance check

    # The penalty is 0 while precision is at or above MIN_PRECISION, then grows as it drops.
    penalty = PENALTY_WEIGHT * max(0.0, MIN_PRECISION - precision)
    score = recall - penalty
    print(f"Trial {trial.number + 1}/{N_TRIALS}: precision {precision:.3f}, "
          f"recall {recall:.3f}, score {score:.4f}")
    return score


def tune(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[dict, optuna.Study]:
    """Run the Optuna search. Return the best hyper-parameters and the study with every trial."""
    print(f"Tuning: {N_TRIALS} trials, each with {CV_FOLDS}-fold time-ordered cross-validation")
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # score_trial prints each trial
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda trial: score_trial(trial, X_train, y_train), n_trials=N_TRIALS)
    print(f"Best trial: #{study.best_trial.number + 1} with score {study.best_value:.4f}")
    return dict(study.best_params), study


# ----------------------------------------------------------------------------
# Step 3: check the model
# ----------------------------------------------------------------------------
def check_bias_variance(model, X_train, y_train, study) -> dict:
    """Compare training recall with cross-validation recall to spot over- or underfitting."""
    _, train_recall = precision_and_recall(y_train, predict_probability(model, X_train))
    cv_recall = study.best_trial.user_attrs["cv_recall"]

    if train_recall - cv_recall > MAX_GAP:
        verdict = "overfitting (high variance): training recall is far above CV recall"
    elif cv_recall < MIN_RECALL:
        verdict = "underfitting (high bias): recall is similar on both but below min_recall"
    else:
        verdict = "good fit: training and cross-validation recall are close and above min_recall"

    return {"train_recall": round(float(train_recall), 4),
            "cv_recall": round(float(cv_recall), 4),
            "verdict": verdict}


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Score the final model on the test rows (rule + model, all machines)."""
    probability = predict_probability(model, X_test)
    flagged = (probability >= THRESHOLD).astype(int)

    scores = {
        "threshold": THRESHOLD,
        "precision": precision_score(y_test, flagged, zero_division=0),
        "recall": recall_score(y_test, flagged, zero_division=0),
        "f1": f1_score(y_test, flagged, zero_division=0),
        "pr_auc": average_precision_score(y_test, probability),
        "roc_auc": roc_auc_score(y_test, probability),
    }
    scores = {name: round(float(value), 4) for name, value in scores.items()}

    tn, fp, fn, tp = confusion_matrix(y_test, flagged, labels=[0, 1]).ravel()
    return {**scores, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


# ----------------------------------------------------------------------------
# Step 4: save the results
# ----------------------------------------------------------------------------
def save_results(model, best_params: dict, study: optuna.Study, metrics: dict) -> None:
    """Write the model, the best parameters, every Optuna trial and the metrics to OUTPUT_DIR."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # The model is saved first, so a problem with the other files can never lose it.
    rule = {"column": STATUS_COLUMN, "failed_value": FAILED_VALUE, "label": 1}
    joblib.dump({"model": model, "features": MODEL_COLUMNS, "threshold": THRESHOLD, "rule": rule},
                OUTPUT_DIR / "model_hist_gradient_boosting.joblib")

    params_with_threshold = {**best_params, "threshold": THRESHOLD}
    (OUTPUT_DIR / "best_params.json").write_text(json.dumps(params_with_threshold, indent=2))
    study.trials_dataframe().to_csv(OUTPUT_DIR / "optuna_trials.csv", index=False)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))


# ----------------------------------------------------------------------------
# Run everything
# ----------------------------------------------------------------------------
def main() -> None:
    X, y = load_data()

    # Split by time: the model is tested on rows that come after the ones it learned from.
    cut = int(len(X) * (1 - TEST_SIZE))
    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]
    print(f"Train: {len(X_train)} rows, test: {len(X_test)} rows (the latest ones)")

    best_params, study = tune(X_train, y_train)

    print(f"Training the final model on all {len(X_train)} training rows")
    model = new_model(**best_params).fit(X_train, y_train)

    test_scores = evaluate(model, X_test, y_test)
    print("TEST SCORES (rule + model, all machines): "
          f"precision {test_scores['precision']:.3f} | recall {test_scores['recall']:.3f} | "
          f"f1 {test_scores['f1']:.3f} | pr_auc {test_scores['pr_auc']:.3f} | "
          f"roc_auc {test_scores['roc_auc']:.3f}")

    bias_variance = check_bias_variance(model, X_train, y_train, study)
    print(f"Bias/variance check, recall: train {bias_variance['train_recall']:.3f} | "
          f"cross-validation {bias_variance['cv_recall']:.3f} | test {test_scores['recall']:.3f} "
          f"-> {bias_variance['verdict']}")

    metrics = {
        "model": "HistGradientBoostingClassifier + failed-machine rule",
        "columns": MODEL_COLUMNS,
        "rows_used": len(X),
        "positive_rate": round(float(y.mean()), 4),
        "failed_machine_rows": int((X[STATUS_COLUMN] == FAILED_VALUE).sum()),
        "split": {"method": "time", "train_rows": len(X_train), "test_rows": len(X_test)},
        "best_params": best_params,
        "test_metrics": test_scores,
        "bias_variance": {**bias_variance, "test_recall": test_scores["recall"]},
    }
    save_results(model, best_params, study, metrics)
    print(f"Done. Files saved in {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()