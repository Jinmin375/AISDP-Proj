"""
Predict `maintenance_required` with one tuned gradient boosting model.

Steps: load the data, split it into train and test rows, drop the columns that do not help
(permutation importance), tune a HistGradientBoostingClassifier with Optuna, then score it
once on the test rows and save the results.

All settings live in config.yaml (the `hist_gradient_boosting` section and the shared `data`
section). The data file comes from src/preprocessing.py. Run it from the project folder:

    python src/machine_learning_1/machine_learning_1.py

To read a different config file, set the CONFIG_PATH environment variable first.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # Draw charts straight to files; there is no screen inside Docker.
import matplotlib.pyplot as plt
import optuna
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

SECTIONS = ["split", "feature_importance", "model", "optuna", "bias_variance", "output"]
log = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    """
    Read config.yaml and return the settings of this model.

    Args:
        path (str): Location of the config.yaml file.

    Returns:
        dict: The sections of `hist_gradient_boosting`, plus `data` (file, target, columns).

    """
    try:
        with open(path, encoding="utf-8") as file:
            config = yaml.safe_load(file)
        settings = {name: config["hist_gradient_boosting"][name] for name in SECTIONS}
        settings["data"] = {
            "path": config["data"]["clean_path"],
            "target": config["data"]["target"],
            "features": config["data"]["sensor_columns"],
        }
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Config file '{path}' not found. Run from the project folder or set CONFIG_PATH."
        ) from e
    except KeyError as e:
        raise KeyError(f"Config file '{path}' is missing the setting {e}.") from e
    return settings


def load_data(settings: dict) -> tuple[pd.DataFrame, pd.Series]:
    """
    Read the cleaned CSV and split it into the sensor columns and the maintenance flag.

    Args:
        settings (dict): The settings returned by load_config.

    Returns:
        tuple[pd.DataFrame, pd.Series]: The feature columns and the 0/1 target.

    """
    data = settings["data"]
    try:
        df = pd.read_csv(data["path"])
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Data file '{data['path']}' not found. "
            "Run from the project folder or fix data.clean_path in config.yaml."
        ) from e

    # A file from an older preprocessing.py has extra columns, so require an exact match.
    wanted = data["features"] + [data["target"]]
    if set(df.columns) != set(wanted):
        raise ValueError(f"'{data['path']}' must have exactly the columns {wanted}, but has "
                         f"{list(df.columns)}. Rebuild it with: python src/preprocessing.py")

    log.info("Loaded %d rows; %.1f%% need maintenance", len(df), 100 * df[data["target"]].mean())
    return df[data["features"]], df[data["target"]].astype(int)


def select_features(settings: dict, X_train: pd.DataFrame,
                    y_train: pd.Series) -> tuple[list[str], pd.DataFrame]:
    """
    Rank the columns by permutation importance and, if apply_filter is on, drop the weak ones.

    Args:
        settings (dict): The settings returned by load_config.
        X_train (pd.DataFrame): Sensor columns of the training rows.
        y_train (pd.Series): 0/1 maintenance flag of the training rows.

    Returns:
        tuple[list[str], pd.DataFrame]: The columns to train on (in their original order) and
            the ranking of every column, with a `selected` column.

    """
    options = settings["feature_importance"]
    seed = settings["split"]["random_state"]

    # Importance is measured on rows the model has not learned from, so hold some back.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=options["validation_size"], stratify=y_train, random_state=seed)
    model = HistGradientBoostingClassifier(**settings["model"]).fit(X_fit, y_fit)

    # Shuffle one column at a time; a big drop in score means the model relies on it.
    result = permutation_importance(model, X_val, y_val, scoring=options["scoring"],
                                    n_repeats=options["n_repeats"], random_state=seed)
    ranking = pd.DataFrame({"feature": X_train.columns,
                            "importance_mean": result.importances_mean,
                            "importance_std": result.importances_std})
    ranking = ranking.sort_values("importance_mean", ascending=False).reset_index(drop=True)

    # With apply_filter off every column is kept; the ranking is still saved.
    if options["apply_filter"]:
        ranking["selected"] = ranking["importance_mean"] > options["min_importance"]
    else:
        ranking["selected"] = True

    selected = set(ranking.loc[ranking["selected"], "feature"])
    features = [column for column in X_train.columns if column in selected]
    log.info("Importance (%s):\n%s", options["scoring"], ranking.round(4).to_string(index=False))
    log.info("Training on %d of %d columns: %s", len(features), X_train.shape[1], features)
    if not features:
        raise ValueError("No column has importance above min_importance "
                         f"({options['min_importance']}). Lower it or set apply_filter to false.")
    return features, ranking


def suggest_param(trial: optuna.Trial, name: str, spec: list | dict) -> float | int | str | None:
    """
    Ask Optuna for one value, following a search_space entry from config.yaml.

    Args:
        trial (optuna.Trial): The trial Optuna is running.
        name (str): Name of the hyper-parameter, for example "learning_rate".
        spec (list | dict): A list of choices, or {low, high, log} for a range of numbers.

    Returns:
        float | int | str | None: The value picked for this trial.

    """
    if isinstance(spec, list):
        return trial.suggest_categorical(name, spec)

    # Whole-number bounds (such as 100 to 300) give a whole number; decimals give a float.
    low, high, use_log = spec["low"], spec["high"], spec.get("log", False)
    if isinstance(low, int) and isinstance(high, int) and not use_log:
        return trial.suggest_int(name, low, high)
    return trial.suggest_float(name, float(low), float(high), log=use_log)


def score_trial(trial: optuna.Trial, settings: dict, X_train: pd.DataFrame,
                y_train: pd.Series) -> float:
    """
    Score one set of hyper-parameters with cross-validation. Higher is better.

    The score is recall - penalty_weight * max(0, min_precision - precision): catch as many
    maintenance cases as possible, but pay a penalty when precision falls below the floor.
    Recall alone would be useless, because flagging every machine gives a recall of 1.

    Args:
        trial (optuna.Trial): The trial Optuna is running. It supplies the values to try.
        settings (dict): The settings returned by load_config.
        X_train (pd.DataFrame): The training columns.
        y_train (pd.Series): 0/1 maintenance flag of the training rows.

    Returns:
        float: The score of this trial.

    """
    options = settings["optuna"]
    goal = options["objective"]

    # One value for every hyper-parameter in the search_space of config.yaml, then the threshold.
    params = {name: suggest_param(trial, name, spec)
              for name, spec in options["search_space"].items()}
    limits = options["threshold"]
    threshold = trial.suggest_float("threshold", limits["low"], limits["high"])

    # Every training row gets a probability from a model that did not see that row.
    # (cross_val_predict returns two columns; [:, 1] is the "needs maintenance" one.)
    folds = StratifiedKFold(options["cv_folds"], shuffle=True, random_state=options["seed"])
    model = HistGradientBoostingClassifier(**settings["model"], **params)
    probabilities = cross_val_predict(
        model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]

    flagged = (probabilities >= threshold).astype(int)
    precision = precision_score(y_train, flagged, zero_division=0)
    recall = recall_score(y_train, flagged, zero_division=0)
    trial.set_user_attr("cv_precision", precision)
    trial.set_user_attr("cv_recall", recall)

    # The penalty is 0 while precision is at or above min_precision, then grows as it drops.
    score = recall - goal["penalty_weight"] * max(0.0, goal["min_precision"] - precision)
    log.info("Trial %d/%d: precision %.3f, recall %.3f, score %.4f",
             trial.number + 1, options["n_trials"], precision, recall, score)
    return score


def tune(settings: dict, X_train: pd.DataFrame,
         y_train: pd.Series) -> tuple[dict, float, optuna.Study]:
    """
    Search for the best hyper-parameters and decision threshold with Optuna.

    Args:
        settings (dict): The settings returned by load_config.
        X_train (pd.DataFrame): The training columns that passed the importance filter.
        y_train (pd.Series): 0/1 maintenance flag of the training rows.

    Returns:
        tuple[dict, float, optuna.Study]: The best hyper-parameters, the best threshold and the
            study that holds every trial.

    """
    options = settings["optuna"]
    log.info("Tuning with Optuna: %d trials, each with %d-fold cross-validation",
             options["n_trials"], options["cv_folds"])

    optuna.logging.set_verbosity(optuna.logging.WARNING)  # score_trial logs each trial
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=options["seed"]))
    # Optuna calls this function once per trial; the lambda passes the data along.
    study.optimize(lambda trial: score_trial(trial, settings, X_train, y_train),
                   n_trials=options["n_trials"], timeout=options["timeout_seconds"])

    # The threshold was tuned together with the model settings but is not one of them.
    best_params = dict(study.best_params)
    threshold = best_params.pop("threshold")
    log.info("Best trial: #%d with score %.4f and threshold %.3f",
             study.best_trial.number + 1, study.best_value, threshold)
    return best_params, threshold, study


def check_bias_variance(settings: dict, model: HistGradientBoostingClassifier,
                        X_train: pd.DataFrame, y_train: pd.Series, threshold: float,
                        study: optuna.Study) -> dict:
    """
    Compare recall on the training rows with cross-validation recall to spot over/underfitting.

    Args:
        settings (dict): The settings returned by load_config.
        model (HistGradientBoostingClassifier): The fitted model.
        X_train (pd.DataFrame): Training columns of the training rows.
        y_train (pd.Series): The true 0/1 flags of the training rows.
        threshold (float): Flag a row as needing maintenance from this probability.
        study (optuna.Study): The finished study; its best trial holds the cross-validation recall.

    Returns:
        dict: train_recall and cv_recall (4 decimals) and a `verdict`: overfitting,
            underfitting or good fit, with a short reason.

    """
    flagged = model.predict_proba(X_train)[:, 1] >= threshold
    train_recall = recall_score(y_train, flagged, zero_division=0)
    cv_recall = study.best_trial.user_attrs["cv_recall"]  # measured by score_trial

    limits = settings["bias_variance"]
    if train_recall - cv_recall > limits["max_gap"]:
        verdict = "overfitting (high variance): training recall is far above CV recall"
    elif cv_recall < limits["min_recall"]:
        verdict = "underfitting (high bias): recall is similar on both but below min_recall"
    else:
        verdict = "good fit: training and cross-validation recall are close and above min_recall"
    return {"train_recall": round(float(train_recall), 4), "cv_recall": round(float(cv_recall), 4),
            "verdict": verdict}


def evaluate(model: HistGradientBoostingClassifier, X: pd.DataFrame, y: pd.Series,
             threshold: float) -> dict:
    """
    Score the trained model on rows it has never seen.

    Args:
        model (HistGradientBoostingClassifier): The fitted model.
        X (pd.DataFrame): Training columns of the test rows.
        y (pd.Series): The true 0/1 maintenance flags.
        threshold (float): Flag a row as needing maintenance from this probability.

    Returns:
        dict: Threshold, precision, recall, f1, pr_auc and roc_auc (4 decimals), plus the
            confusion-matrix counts tn, fp, fn and tp.

    """
    probabilities = model.predict_proba(X)[:, 1]
    flagged = (probabilities >= threshold).astype(int)
    scores = {
        "threshold": threshold,
        "precision": precision_score(y, flagged, zero_division=0),
        "recall": recall_score(y, flagged, zero_division=0),
        "f1": f1_score(y, flagged, zero_division=0),
        "pr_auc": average_precision_score(y, probabilities),
        "roc_auc": roc_auc_score(y, probabilities),
    }
    scores = {name: round(float(value), 4) for name, value in scores.items()}

    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return {**scores, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def plot_importance(importance: pd.DataFrame, path: Path, dpi: int) -> None:
    """
    Save the importance of each column as a bar chart (blue = used, grey = dropped).

    Args:
        importance (pd.DataFrame): Ranking with the columns feature, importance_mean and selected.
        path (Path): Where to save the PNG file.
        dpi (int): Resolution of the picture.

    """
    ranking = importance.sort_values("importance_mean")
    colors = ["#2a78d6" if used else "#b5b3ad" for used in ranking["selected"]]

    figure, axis = plt.subplots(figsize=(8, 3))
    axis.barh(ranking["feature"], ranking["importance_mean"], color=colors)
    axis.set_xlabel("Drop in score when the column is shuffled")
    axis.set_title("Feature importance (blue = used for training, grey = dropped)", loc="left")
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def run(settings: dict) -> None:
    """
    Run the whole pipeline: load the data, train, test and save.

    Args:
        settings (dict): The settings returned by load_config.

    """
    start = time.time()
    output_dir = Path(settings["output"]["output_dir"])
    X, y = load_data(settings)

    # stratify keeps the share of maintenance cases the same in the training and test rows.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings["split"]["test_size"], stratify=y,
        random_state=settings["split"]["random_state"])
    log.info("Train: %d rows, test: %d rows", len(X_train), len(X_test))

    features, importance = select_features(settings, X_train, y_train)
    best_params, threshold, study = tune(settings, X_train[features], y_train)

    log.info("Training the final model on all %d training rows", len(X_train))
    model = HistGradientBoostingClassifier(**settings["model"], **best_params)
    model.fit(X_train[features], y_train)

    scores = evaluate(model, X_test[features], y_test, threshold)
    log.info("Test scores: precision %.3f | recall %.3f | f1 %.3f | pr_auc %.3f | roc_auc %.3f",
             scores["precision"], scores["recall"], scores["f1"], scores["pr_auc"],
             scores["roc_auc"])

    bias_variance = check_bias_variance(
        settings, model, X_train[features], y_train, threshold, study)
    log.info("Bias/variance check, recall: train %.3f | cross-validation %.3f | test %.3f -> %s",
             bias_variance["train_recall"], bias_variance["cv_recall"], scores["recall"],
             bias_variance["verdict"])

    # The model is saved first, so a problem with the other files can never lose it.
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "threshold": threshold},
                output_dir / "model_hist_gradient_boosting.joblib")
    best = {**best_params, "threshold": threshold}
    (output_dir / "best_params.json").write_text(json.dumps(best, indent=2))
    study.trials_dataframe().to_csv(output_dir / "optuna_trials.csv", index=False)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    plot_importance(importance, output_dir / "feature_importance.png",
                    settings["output"]["figure_dpi"])

    runtime = time.time() - start
    metrics = {
        "model": "HistGradientBoostingClassifier",
        "rows_used": len(X),
        "positive_rate": round(float(y.mean()), 4),
        "importance_filter": settings["feature_importance"]["apply_filter"],
        "selected_features": features,
        "dropped_features": [column for column in X.columns if column not in features],
        "best_params": best_params,
        "test_metrics": scores,
        "bias_variance": {**bias_variance, "test_recall": scores["recall"]},
        "runtime_seconds": round(runtime, 1),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Finished in %.0f seconds. Files saved in %s", runtime, output_dir.resolve())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    # CONFIG_PATH lets you point to another config file without changing the code.
    run(load_config(os.environ.get("CONFIG_PATH", "config.yaml")))