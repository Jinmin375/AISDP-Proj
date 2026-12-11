"""
Model 1 (no machine_id): predict `maintenance_required` with a tuned gradient boosting model.

The model never sees machine_id. It learns from the five sensors, and from machine_status
when hist_gradient_boosting.rule.tree_on_failed is true.

What the script does, in order:
  1. Load the settings from config.yaml and the clean data, in time order.
  2. Split by time: the first 80% of the timeline trains, the last 20% tests.
  3. Tune the model with Optuna. Every trial is scored with cross-validation on the training rows only.
  4. Fill the missing temperatures (FeatureEngineer in src/preprocessing.py, as in models 2 and 3):
     the fill value is learned from the training rows only, then used for the test rows too.
  5. Train the final model, test it once on the test rows, and save the results.

Machines that have already failed (machine_status == 2) always need maintenance.
hist_gradient_boosting.rule.tree_on_failed in config.yaml decides how they are handled:
  true  = keep them, give the model machine_status, and set their probability to 1.0 (the rule).
  false = leave them out of training AND testing; the model sees the 5 sensors only.
          This is the honest sensors-only score, so recall is lower than with true.

All settings are in config.yaml. Run it from the project folder:

    python src/machine_learning_1/machine_learning_1_no_machine_id.py

To use a different config file, set the CONFIG_PATH environment variable first
(macOS: export CONFIG_PATH=other.yaml, Windows: set CONFIG_PATH=other.yaml).
"""
import json
import os
import sys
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/preprocessing.py
from preprocessing import FeatureEngineer  # noqa: E402

# Column names written by src/preprocessing.py. They are fixed by the pipeline, not by us.
TIME_COLUMN = "timestamp"
MACHINE_COLUMN = "machine_id"  # only used to sort rows in time order, never given to the model
STATUS_COLUMN = "machine_status"


# ----------------------------------------------------------------------------
# Step 1: settings and data
# ----------------------------------------------------------------------------
def load_settings(config_path: str) -> dict:
    """
    Read config.yaml and return every setting this script needs in one flat dictionary.

    Args:
        config_path (str): path to the YAML config file.

    Returns:
        dict: the settings, e.g. settings["threshold"] or settings["n_trials"].

    Raises:
        FileNotFoundError: if the config file does not exist.
    """
    try:
        with open(config_path, encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Config file '{config_path}' not found. Run from the project folder."
        ) from error

    model_config = config["hist_gradient_boosting"]
    settings = {
        "config": config,                                             # FeatureEngineer reads its own settings from this
        "data_path": config["data"]["clean_path"],
        "target": config["data"]["target"],
        "sensors": config["data"]["sensor_columns"],
        "threshold": config["evaluation"]["threshold"],               # flag a row at or above this probability
        "failed_value": config["preprocessing"]["failed_status_value"],  # machine_status 2 = machine has failed
        "keep_failed": model_config["rule"]["tree_on_failed"],         # true = keep failed machines, false = leave them out
        "test_size": model_config["split"]["test_size"],
        "model_settings": model_config["model"],                       # fixed settings, not tuned
        "n_trials": model_config["optuna"]["n_trials"],
        "cv_folds": model_config["optuna"]["cv_folds"],
        "seed": model_config["optuna"]["seed"],
        "search_space": model_config["optuna"]["search_space"],        # which values Optuna may try
        "min_precision": model_config["optuna"]["objective"]["min_precision"],
        "penalty_weight": model_config["optuna"]["objective"]["penalty_weight"],
        "max_gap": model_config["bias_variance"]["max_gap"],
        "min_recall": model_config["bias_variance"]["min_recall"],
        "output_dir": Path(model_config["output"]["output_dir"]),
    }
    return settings


def load_data(data_path: str, target: str, model_columns: list[str], failed_value: int,
              keep_failed: bool) -> tuple[pd.DataFrame, pd.Series, int]:
    """
    Read the clean CSV and return the model columns (X) and the 0/1 target (y), in time order.

    Args:
        data_path (str): path to the clean CSV written by src/preprocessing.py.
        target (str): name of the target column.
        model_columns (list[str]): the columns the model learns from (machine_id is not one of them).
        failed_value (int): the machine_status value that means "machine has failed".
        keep_failed (bool): false = drop the rows of failed machines before anything else.

    Returns:
        tuple[pd.DataFrame, pd.Series, int]: X, y (sorted by time) and how many failed-machine rows
            the file had.

    Raises:
        FileNotFoundError: if the CSV does not exist.
    """
    try:
        readings = pd.read_csv(data_path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Data file '{data_path}' not found. Run from the project folder, "
            "after python src/preprocessing.py."
        ) from error

    # Put the rows in time order, so "the last 20%" really is the most recent data.
    # machine_id is only a tiebreaker here (same timestamp), so the split is the same on every run.
    readings = readings.sort_values([TIME_COLUMN, MACHINE_COLUMN]).reset_index(drop=True)

    failed = readings[STATUS_COLUMN] == failed_value
    if not keep_failed:
        readings = readings.loc[~failed].reset_index(drop=True)  # failed machines are left out entirely

    X = readings[model_columns]  # machine_id is left out on purpose
    y = readings[target].astype(int)
    print(f"Loaded {len(X)} rows ({int(failed.sum())} failed-machine rows "
          f"{'kept' if keep_failed else 'left out'}). {100 * y.mean():.1f}% need maintenance.")
    return X, y, int(failed.sum())


def split_by_time(X: pd.DataFrame, y: pd.Series, test_size: float):
    """
    Split rows that are already in time order: the oldest rows train, the newest rows test.

    Args:
        X (pd.DataFrame): model columns, in time order.
        y (pd.Series): target, in the same order.
        test_size (float): share of the newest rows used for testing, e.g. 0.2.

    Returns:
        tuple: X_train, X_test, y_train, y_test.
    """
    cut = int(len(X) * (1 - test_size))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


# ----------------------------------------------------------------------------
# Model and rule
# ----------------------------------------------------------------------------
def new_model(model_settings: dict, **tuned_params) -> HistGradientBoostingClassifier:
    """
    Create an untrained model from the fixed settings plus the tuned ones.

    Args:
        model_settings (dict): fixed settings from config.yaml (not tuned).
        **tuned_params: hyper-parameters chosen by Optuna, e.g. learning_rate=0.1.

    Returns:
        HistGradientBoostingClassifier: a model that is not trained yet.
    """
    return HistGradientBoostingClassifier(**model_settings, **tuned_params)


def predict_probability(model: HistGradientBoostingClassifier, X: pd.DataFrame,
                        failed_value: int) -> np.ndarray:
    """
    Return the chance of maintenance for each row. A failed machine always gets 1.0
    (only when X has the machine_status column, i.e. tree_on_failed is true).

    Args:
        model (HistGradientBoostingClassifier): a trained model.
        X (pd.DataFrame): rows to predict, with the machine_status column if the rule is used.
        failed_value (int): the machine_status value that means "machine has failed".

    Returns:
        np.ndarray: one probability between 0 and 1 per row.
    """
    probability = model.predict_proba(X)[:, 1]  # column 1 = chance of class 1 (maintenance needed)
    if STATUS_COLUMN in X.columns:
        already_failed = (X[STATUS_COLUMN] == failed_value).to_numpy()
        probability[already_failed] = 1.0  # the rule
    return probability


def precision_and_recall(y_true: pd.Series, probability: np.ndarray,
                         threshold: float) -> tuple[float, float]:
    """
    Flag rows at or above the threshold, then return precision and recall.

    Args:
        y_true (pd.Series): the real 0/1 labels.
        probability (np.ndarray): predicted probability per row.
        threshold (float): flag a row when its probability is at or above this value.

    Returns:
        tuple[float, float]: (precision, recall).
    """
    flagged = (probability >= threshold).astype(int)
    precision = precision_score(y_true, flagged, zero_division=0)
    recall = recall_score(y_true, flagged, zero_division=0)
    return precision, recall


# ----------------------------------------------------------------------------
# Step 2: tune with Optuna
# ----------------------------------------------------------------------------
def suggest_value(trial: optuna.Trial, name: str, space: dict):
    """
    Ask Optuna for one value of one hyper-parameter, using its search space from config.yaml.

    Args:
        trial (optuna.Trial): the current Optuna trial.
        name (str): the hyper-parameter name, e.g. "learning_rate".
        space (dict): its search space: type (float, int or categorical) plus low/high/log or choices.

    Returns:
        The value Optuna picked for this trial.

    Raises:
        ValueError: if the type is not float, int or categorical.
    """
    kind = space["type"]
    if kind == "float":
        return trial.suggest_float(name, space["low"], space["high"], log=space.get("log", False))
    if kind == "int":
        return trial.suggest_int(name, space["low"], space["high"], log=space.get("log", False))
    if kind == "categorical":
        return trial.suggest_categorical(name, space["choices"])
    raise ValueError(f"search_space.{name}: unknown type '{kind}' (use float, int or categorical)")


def score_trial(trial: optuna.Trial, X_train: pd.DataFrame, y_train: pd.Series,
                settings: dict) -> float:
    """
    Score one set of hyper-parameters. Higher is better.

    Score = recall - penalty_weight * (how far precision is below min_precision).
    Recall alone is useless, because flagging every machine gives a recall of 1.

    Args:
        trial (optuna.Trial): the current Optuna trial, which picks the values to try.
        X_train (pd.DataFrame): training rows only, with the temperature still missing in places
            (the test rows are never used here).
        y_train (pd.Series): training labels.
        settings (dict): the dictionary returned by load_settings.

    Returns:
        float: the score of this trial.
    """
    # The values Optuna tries in this trial.
    params = {name: suggest_value(trial, name, space)
              for name, space in settings["search_space"].items()}

    # Time-ordered cross-validation: each fold trains on earlier rows and predicts later rows.
    # The first block of the timeline is only ever used for training, so it is not scored
    # (its probability stays NaN).
    probability = np.full(len(X_train), np.nan)
    for train_rows, valid_rows in TimeSeriesSplit(settings["cv_folds"]).split(X_train):
        # Fit the fill value on this fold's training rows only, so the validation rows never influence it.
        features = FeatureEngineer(settings["config"])
        X_fold_train = features.fit_transform(X_train.iloc[train_rows])
        X_fold_valid = features.transform(X_train.iloc[valid_rows])

        model = new_model(settings["model_settings"], **params).fit(
            X_fold_train, y_train.iloc[train_rows])
        probability[valid_rows] = predict_probability(
            model, X_fold_valid, settings["failed_value"])

    scored = ~np.isnan(probability)  # True only for the rows that were predicted in a validation fold
    precision, recall = precision_and_recall(y_train[scored], probability[scored], settings["threshold"])
    trial.set_user_attr("cv_recall", recall)  # used later by the bias/variance check

    # The penalty is 0 while precision is at or above min_precision, then grows as it drops.
    penalty = settings["penalty_weight"] * max(0.0, settings["min_precision"] - precision)
    score = recall - penalty
    print(f"Trial {trial.number + 1}/{settings['n_trials']}: precision {precision:.3f}, "
          f"recall {recall:.3f}, score {score:.4f}")
    return score


def tune(X_train: pd.DataFrame, y_train: pd.Series, settings: dict) -> tuple[dict, optuna.Study]:
    """
    Run the Optuna search.

    Args:
        X_train (pd.DataFrame): training rows, before the missing temperatures are filled.
        y_train (pd.Series): training labels.
        settings (dict): the dictionary returned by load_settings.

    Returns:
        tuple[dict, optuna.Study]: the best hyper-parameters, and the study holding every trial.
    """
    print(f"Tuning: {settings['n_trials']} trials, each with "
          f"{settings['cv_folds']}-fold time-ordered cross-validation")
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # score_trial prints each trial itself
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=settings["seed"]))
    study.optimize(lambda trial: score_trial(trial, X_train, y_train, settings),
                   n_trials=settings["n_trials"])
    print(f"Best trial: #{study.best_trial.number + 1} with score {study.best_value:.4f}")
    return dict(study.best_params), study


# ----------------------------------------------------------------------------
# Step 3: check the model
# ----------------------------------------------------------------------------
def check_bias_variance(model: HistGradientBoostingClassifier, X_train: pd.DataFrame,
                        y_train: pd.Series, study: optuna.Study, settings: dict) -> dict:
    """
    Compare training recall with cross-validation recall to spot over- or underfitting.

    Args:
        model (HistGradientBoostingClassifier): the final trained model.
        X_train (pd.DataFrame): training rows.
        y_train (pd.Series): training labels.
        study (optuna.Study): the finished study (holds the best trial's cross-validation recall).
        settings (dict): the dictionary returned by load_settings.

    Returns:
        dict: train_recall, cv_recall and a written verdict.
    """
    probability = predict_probability(model, X_train, settings["failed_value"])
    _, train_recall = precision_and_recall(y_train, probability, settings["threshold"])
    cv_recall = study.best_trial.user_attrs["cv_recall"]

    if train_recall - cv_recall > settings["max_gap"]:
        verdict = "overfitting (high variance): training recall is far above CV recall"
    elif cv_recall < settings["min_recall"]:
        verdict = "underfitting (high bias): recall is similar on both but below min_recall"
    else:
        verdict = "good fit: training and cross-validation recall are close and above min_recall"

    return {"train_recall": round(float(train_recall), 4),
            "cv_recall": round(float(cv_recall), 4),
            "verdict": verdict}


def evaluate(model: HistGradientBoostingClassifier, X_test: pd.DataFrame, y_test: pd.Series,
             settings: dict) -> dict:
    """
    Score the final model on the test rows (rule + model if tree_on_failed is true, else model only).

    Args:
        model (HistGradientBoostingClassifier): the final trained model.
        X_test (pd.DataFrame): test rows.
        y_test (pd.Series): test labels.
        settings (dict): the dictionary returned by load_settings.

    Returns:
        dict: threshold, precision, recall, f1, pr_auc, roc_auc and the confusion matrix counts.
    """
    probability = predict_probability(model, X_test, settings["failed_value"])
    flagged = (probability >= settings["threshold"]).astype(int)

    scores = {
        "threshold": settings["threshold"],
        "precision": precision_score(y_test, flagged, zero_division=0),
        "recall": recall_score(y_test, flagged, zero_division=0),
        "f1": f1_score(y_test, flagged, zero_division=0),
        "pr_auc": average_precision_score(y_test, probability),
        "roc_auc": roc_auc_score(y_test, probability),
    }
    scores = {name: round(float(value), 4) for name, value in scores.items()}

    # ravel() turns the 2x2 table into four numbers; labels=[0, 1] keeps the order fixed.
    tn, fp, fn, tp = confusion_matrix(y_test, flagged, labels=[0, 1]).ravel()
    return {**scores, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


# ----------------------------------------------------------------------------
# Step 4: save the results
# ----------------------------------------------------------------------------
def save_results(model: HistGradientBoostingClassifier, features: FeatureEngineer, best_params: dict,
                 study: optuna.Study, metrics: dict, model_columns: list[str], settings: dict) -> None:
    """
    Write the model, the best parameters, every Optuna trial and the metrics to the output folder.
    Files get a "_no_machine_id" ending, so they never overwrite the results of the original script.

    Args:
        model (HistGradientBoostingClassifier): the final trained model.
        features (FeatureEngineer): the fitted preparation step (holds the temperature fill value).
        best_params (dict): the best hyper-parameters found by Optuna.
        study (optuna.Study): the finished study.
        metrics (dict): everything to write to the metrics file.
        model_columns (list[str]): the columns the model expects, saved so it can be reused later.
        settings (dict): the dictionary returned by load_settings.
    """
    output_dir = settings["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # The model is saved first, so a problem with the other files can never lose it.
    rule = ({"column": STATUS_COLUMN, "failed_value": settings["failed_value"], "label": 1}
            if settings["keep_failed"] else None)
    joblib.dump({"model": model, "features": model_columns, "preparation": features,
                 "threshold": settings["threshold"], "rule": rule},
                output_dir / "model_hist_gradient_boosting_no_machine_id.joblib")

    params_with_threshold = {**best_params, "threshold": settings["threshold"]}
    (output_dir / "best_params_no_machine_id.json").write_text(json.dumps(params_with_threshold, indent=2))
    study.trials_dataframe().to_csv(output_dir / "optuna_trials_no_machine_id.csv", index=False)
    (output_dir / "metrics_no_machine_id.json").write_text(json.dumps(metrics, indent=2))


# ----------------------------------------------------------------------------
# Run everything
# ----------------------------------------------------------------------------
def main() -> None:
    """Run the full pipeline: load, split, tune, train, test, check and save."""
    # The config path can be changed with the CONFIG_PATH environment variable.
    settings = load_settings(os.environ.get("CONFIG_PATH", "config.yaml"))

    # The model learns from the five sensors (and machine_status if failed machines are kept). No machine_id.
    model_columns = settings["sensors"] + ([STATUS_COLUMN] if settings["keep_failed"] else [])

    X, y, failed_rows = load_data(settings["data_path"], settings["target"], model_columns,
                                  settings["failed_value"], settings["keep_failed"])

    # Split by time: the model is tested on rows that come after the ones it learned from.
    X_train, X_test, y_train, y_test = split_by_time(X, y, settings["test_size"])
    print(f"Train: {len(X_train)} rows, test: {len(X_test)} rows (the latest ones)")

    best_params, study = tune(X_train, y_train, settings)

    # Fill the missing temperatures. The fill value is learned from the training rows only,
    # then the same value is used for the test rows, so the test rows never influence it.
    features = FeatureEngineer(settings["config"])
    X_train = features.fit_transform(X_train)
    X_test = features.transform(X_test)
    print(f"Missing temperatures filled with {features.temperature_fill_:.2f} (from the training rows)")

    print(f"Training the final model on all {len(X_train)} training rows")
    model = new_model(settings["model_settings"], **best_params).fit(X_train, y_train)

    test_scores = evaluate(model, X_test, y_test, settings)
    print(f"TEST SCORES ({'rule + model, all machines' if settings['keep_failed'] else 'model only, failed machines left out'}): "
          f"precision {test_scores['precision']:.3f} | recall {test_scores['recall']:.3f} | "
          f"f1 {test_scores['f1']:.3f} | pr_auc {test_scores['pr_auc']:.3f} | "
          f"roc_auc {test_scores['roc_auc']:.3f}")

    bias_variance = check_bias_variance(model, X_train, y_train, study, settings)
    print(f"Bias/variance check, recall: train {bias_variance['train_recall']:.3f} | "
          f"cross-validation {bias_variance['cv_recall']:.3f} | test {test_scores['recall']:.3f} "
          f"-> {bias_variance['verdict']}")

    metrics = {
        "model": "HistGradientBoostingClassifier (no machine_id)"
                 + (" + failed-machine rule" if settings["keep_failed"] else ", failed machines left out"),
        "tree_on_failed": settings["keep_failed"],
        "columns": list(X_train.columns),  # the model columns plus the flag columns added by FeatureEngineer
        "temperature_fill": round(float(features.temperature_fill_), 4),
        "rows_used": len(X),
        "positive_rate": round(float(y.mean()), 4),
        "failed_machine_rows": failed_rows,  # in the file; they are only used when tree_on_failed is true
        "split": {"method": "time", "train_rows": len(X_train), "test_rows": len(X_test)},
        "best_params": best_params,
        "test_metrics": test_scores,
        "bias_variance": {**bias_variance, "test_recall": test_scores["recall"]},
    }
    save_results(model, features, best_params, study, metrics, list(X_train.columns), settings)
    print(f"Done. Files saved in {settings['output_dir'].resolve()}")


if __name__ == "__main__":
    main()