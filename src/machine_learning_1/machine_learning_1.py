"""
Predict `maintenance_required` with one tuned gradient boosting model.

Steps: load the data, split it into train and test rows, rank the columns by permutation
importance, tune a HistGradientBoostingClassifier with Optuna, then score it once on the
test rows and save the results.

Every setting lives in config.yaml (the `hist_gradient_boosting` section plus the shared
`data` section). The data file comes from src/preprocessing.py. Run it from the project folder:

    python src/machine_learning_1/machine_learning_1.py

To read a different config file, set the CONFIG_PATH environment variable first.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import timedelta
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # Draw charts straight to files; there is no screen inside Docker.
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

REQUIRED_SECTIONS = ["split", "feature_importance", "model", "optuna", "output"]
log = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    """
    Read config.yaml and return the settings of this model.

    The data file, target column and sensor columns are shared by every model, so they are
    read from the shared `data` section and added to the settings as `data`.

    Args:
        path (str): Location of the config.yaml file.

    Returns:
        dict: The `hist_gradient_boosting` section of the config, plus the `data` settings.

    """
    try:
        with open(path, encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Config file '{path}' not found. Run from the project folder or set CONFIG_PATH."
        ) from e
    except yaml.YAMLError as e:
        raise ValueError(f"Config file '{path}' is not valid YAML: {e}") from e

    # Add the settings that every model shares to this model's own settings.
    try:
        settings = config["hist_gradient_boosting"]
        settings["data"] = {
            "path": config["data"]["clean_path"],
            "target": config["data"]["target"],
            "features": config["data"]["sensor_columns"],
        }
    except KeyError as e:
        raise KeyError(f"Config file '{path}' is missing the setting {e}.") from e

    # Stop now if a whole section is missing, not after the slow importance step.
    missing = [name for name in REQUIRED_SECTIONS if name not in settings]
    if missing:
        raise KeyError(f"Config file '{path}': hist_gradient_boosting is missing {missing}.")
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

    # The cleaned file must hold exactly the sensor columns and the target. A missing column
    # is a typo in config.yaml. An extra column means the file was made by an older
    # preprocessing.py and may still contain machines that already failed.
    expected = data["features"] + [data["target"]]
    missing = [column for column in expected if column not in df.columns]
    if missing:
        raise KeyError(f"Columns {missing} are not in '{data['path']}'. Found: {list(df.columns)}")
    extra = [column for column in df.columns if column not in expected]
    if extra:
        raise ValueError(f"'{data['path']}' has the extra columns {extra}. "
                         "Rebuild it with: python src/preprocessing.py")

    log.info("Loaded %d rows; %.1f%% need maintenance", len(df), 100 * df[data["target"]].mean())
    return df[data["features"]], df[data["target"]].astype(int)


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

    # Whole-number bounds (such as 100 to 300) give a whole-number parameter; decimals give a float.
    low, high, use_log = spec["low"], spec["high"], spec.get("log", False)
    if isinstance(low, int) and isinstance(high, int) and not use_log:
        return trial.suggest_int(name, low, high)
    return trial.suggest_float(name, float(low), float(high), log=use_log)


def plot_importance(importance: pd.DataFrame, path: Path, dpi: int) -> None:
    """
    Draw the importance of each column as a bar chart and save it as a picture.

    Args:
        importance (pd.DataFrame): Ranking with the columns feature, importance_mean,
            importance_std and selected.
        path (Path): Where to save the PNG file.
        dpi (int): Resolution of the picture.

    """
    # Blue bars are the columns used for training, grey bars the ones that were dropped.
    ranking = importance.sort_values("importance_mean")
    colors = ["#2a78d6" if used else "#b5b3ad" for used in ranking["selected"]]

    # The chart gets taller with more columns. The thin lines (xerr) show how much the
    # importance changed between the shuffles.
    figure, axis = plt.subplots(figsize=(8, 0.6 * len(ranking) + 1.5))
    axis.barh(ranking["feature"], ranking["importance_mean"], xerr=ranking["importance_std"],
              color=colors, capsize=3)
    axis.set_xlabel("Permutation importance (drop in score when the column is shuffled)")
    axis.set_title("Feature importance (blue = used for training, grey = dropped)", loc="left")
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


class MaintenanceModel:
    """
    Gradient boosting model that flags machines which need maintenance.

    Create it with the settings, call train(), then predict(), evaluate() and save().
    """

    def __init__(self, settings: dict) -> None:
        """
        Store the settings. Nothing is trained yet.

        Args:
            settings (dict): The settings returned by load_config.

        """
        self.settings = settings                 # attribute: all settings from config.yaml
        self.fixed_params = settings["model"]    # attribute: model settings that are not tuned
        self.features = []                       # attribute: columns used for training
        self.importance = None                   # attribute: importance ranking of every column
        self.best_params = {}                    # attribute: hyper-parameters found by Optuna
        self.threshold = 0.5                     # attribute: flag a machine from this probability
        self.study = None                        # attribute: the Optuna study with every trial
        self.model = None                        # attribute: the fitted classifier, once trained

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Choose the columns, tune the model and fit it on all training rows.

        Args:
            X_train (pd.DataFrame): Sensor columns of the training rows.
            y_train (pd.Series): 0/1 maintenance flag of the training rows.

        """
        self._rank_features(X_train, y_train)
        self._tune(X_train[self.features], y_train)

        log.info("Training the final model on all %d training rows", len(X_train))
        self.model = HistGradientBoostingClassifier(**self.fixed_params, **self.best_params)
        self.model.fit(X_train[self.features], y_train)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Give the probability that each row needs maintenance.

        Args:
            X (pd.DataFrame): Sensor columns of the rows to score.

        Returns:
            np.ndarray: One probability between 0 and 1 per row.

        """
        if self.model is None:
            raise ValueError("The model is not trained yet. Call train() first.")
        return self.model.predict_proba(X[self.features])[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Flag the rows that need maintenance, using the threshold found while tuning.

        Args:
            X (pd.DataFrame): Sensor columns of the rows to score.

        Returns:
            np.ndarray: 1 for a row that needs maintenance, 0 for a row that does not.

        """
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Score the trained model on rows it has never seen.

        Args:
            X (pd.DataFrame): Sensor columns of the test rows.
            y (pd.Series): The true 0/1 maintenance flags.

        Returns:
            dict: The threshold, precision, recall, f1, pr_auc and roc_auc (rounded to 4
                decimals) and the confusion-matrix counts tn, fp, fn and tp.

        """
        probabilities = self.predict_proba(X)
        flagged = self.predict(X)

        # The 2x2 confusion matrix flattens into these four counts, in this order.
        tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
        return {
            "threshold": round(self.threshold, 4),
            "precision": round(precision_score(y, flagged, zero_division=0), 4),
            "recall": round(recall_score(y, flagged, zero_division=0), 4),
            "f1": round(f1_score(y, flagged, zero_division=0), 4),
            "pr_auc": round(average_precision_score(y, probabilities), 4),
            "roc_auc": round(roc_auc_score(y, probabilities), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

    def save(self, output_dir: Path) -> None:
        """
        Write the model and the files that explain it into a folder.

        Args:
            output_dir (Path): Folder for the files. It is created when it does not exist.

        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save the model first, so a problem with the other files can never lose it.
        joblib.dump({"model": self.model, "features": self.features, "threshold": self.threshold},
                    output_dir / "model_hist_gradient_boosting.joblib")
        best = {**self.best_params, "threshold": self.threshold}
        (output_dir / "best_params.json").write_text(json.dumps(best, indent=2))
        self.study.trials_dataframe().to_csv(output_dir / "optuna_trials.csv", index=False)
        self.importance.to_csv(output_dir / "feature_importance.csv", index=False)
        plot_importance(self.importance, output_dir / "feature_importance.png",
                        self.settings["output"]["figure_dpi"])

    def _rank_features(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Measure how much each column matters and, if apply_filter is on, drop the weak ones.

        Args:
            X_train (pd.DataFrame): Sensor columns of the training rows.
            y_train (pd.Series): 0/1 maintenance flag of the training rows.

        """
        settings = self.settings["feature_importance"]
        seed = self.settings["split"]["random_state"]
        log.info("Ranking the %d columns by permutation importance (%d shuffles each)",
                 X_train.shape[1], settings["n_repeats"])

        # Importance must be measured on rows the model has not learned from, so set a part
        # of the training rows aside and fit a first model on the rest.
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train, y_train, test_size=settings["validation_size"], stratify=y_train,
            random_state=seed)
        model = HistGradientBoostingClassifier(**self.fixed_params).fit(X_fit, y_fit)

        # Shuffle one column at a time and see how much the score drops. A big drop means the
        # model relies on that column; no drop means the column is not needed.
        result = permutation_importance(
            model, X_val, y_val, scoring=settings["scoring"],
            n_repeats=settings["n_repeats"], random_state=seed)
        ranking = pd.DataFrame({"feature": X_train.columns,
                                "importance_mean": result.importances_mean,
                                "importance_std": result.importances_std})
        ranking = ranking.sort_values("importance_mean", ascending=False).reset_index(drop=True)

        # With apply_filter on, keep only the columns whose importance is above min_importance.
        # With it off, keep every column (the ranking is still saved so you can see it).
        if settings["apply_filter"]:
            ranking["selected"] = ranking["importance_mean"] > settings["min_importance"]
        else:
            ranking["selected"] = True
        self.importance = ranking

        # Keep the selected columns in their original order.
        selected = set(ranking.loc[ranking["selected"], "feature"])
        self.features = [column for column in X_train.columns if column in selected]
        log.info("Permutation importance (%s):\n%s", settings["scoring"],
                 ranking.round(4).to_string(index=False))
        log.info("Training on %d of %d columns: %s",
                 len(self.features), X_train.shape[1], self.features)
        if not self.features:
            raise ValueError(
                f"No column has importance above min_importance ({settings['min_importance']}). "
                "Lower it or set apply_filter to false.")

    def _tune(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Search for the best hyper-parameters and decision threshold with Optuna.

        Args:
            X_train (pd.DataFrame): The training columns that passed the importance filter.
            y_train (pd.Series): 0/1 maintenance flag of the training rows.

        """
        settings = self.settings["optuna"]
        log.info("Tuning with Optuna: %d trials, each with %d-fold cross-validation",
                 settings["n_trials"], settings["cv_folds"])

        # _score_trial logs one line per trial, so silence Optuna's own progress lines.
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=settings["seed"]))
        # Optuna calls the function once per trial; the lambda passes the training data along.
        self.study.optimize(lambda trial: self._score_trial(trial, X_train, y_train),
                            n_trials=settings["n_trials"], timeout=settings["timeout_seconds"])

        # The threshold was tuned together with the model settings, but it is not a model
        # setting, so keep it apart from them.
        self.best_params = dict(self.study.best_params)
        self.threshold = self.best_params.pop("threshold")
        log.info("Best trial: #%d with score %.4f and threshold %.3f",
                 self.study.best_trial.number + 1, self.study.best_value, self.threshold)

    def _score_trial(self, trial: optuna.Trial, X_train: pd.DataFrame, y_train: pd.Series) -> float:
        """
        Score one set of hyper-parameters with cross-validation. Higher is better.

        The score is recall - penalty_weight * max(0, min_precision - precision): catch as many
        maintenance cases as possible, but pay a penalty when precision falls below the floor.
        Recall alone would be useless, because flagging every machine gives a recall of 1.

        Args:
            trial (optuna.Trial): The trial Optuna is running. It supplies the values to try.
            X_train (pd.DataFrame): The training columns.
            y_train (pd.Series): 0/1 maintenance flag of the training rows.

        Returns:
            float: The score of this trial.

        """
        settings = self.settings["optuna"]
        goal = settings["objective"]
        log.info("Trial %d/%d: cross-validating...", trial.number + 1, settings["n_trials"])

        # Ask Optuna for a value of every hyper-parameter listed in the search_space of
        # config.yaml, and then for the threshold.
        params = {name: suggest_param(trial, name, spec)
                  for name, spec in settings["search_space"].items()}
        threshold = trial.suggest_float(
            "threshold", settings["threshold"]["low"], settings["threshold"]["high"])

        # Split the training rows into folds that each hold the same share of maintenance cases.
        folds = StratifiedKFold(settings["cv_folds"], shuffle=True, random_state=settings["seed"])

        # Fixed settings from config.yaml plus the values Optuna picked for this trial.
        model = HistGradientBoostingClassifier(**self.fixed_params, **params)

        # Every training row gets a probability from a model that did not see that row.
        # (cross_val_predict returns two columns; [:, 1] is the "needs maintenance" one.)
        probabilities = cross_val_predict(
            model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]

        # Flag the rows at or above the threshold and measure how good the flags are.
        flagged = (probabilities >= threshold).astype(int)
        precision = precision_score(y_train, flagged, zero_division=0)
        recall = recall_score(y_train, flagged, zero_division=0)
        trial.set_user_attr("cv_precision", precision)
        trial.set_user_attr("cv_recall", recall)

        # The penalty is 0 while precision is at or above min_precision, then grows as it drops.
        score = recall - goal["penalty_weight"] * max(0.0, goal["min_precision"] - precision)
        log.info("Trial %d/%d: precision %.3f, recall %.3f, score %.4f",
                 trial.number + 1, settings["n_trials"], precision, recall, score)
        return score


def run(settings: dict) -> None:
    """
    Run the whole pipeline: load the data, train, test and save.

    Args:
        settings (dict): The settings returned by load_config.

    """
    start = time.time()
    output_dir = Path(settings["output"]["output_dir"])
    X, y = load_data(settings)

    # Hold some rows back for the final test. stratify keeps the share of maintenance cases
    # the same in the training and the test rows.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings["split"]["test_size"], stratify=y,
        random_state=settings["split"]["random_state"])
    log.info("Train: %d rows, test: %d rows", len(X_train), len(X_test))

    model = MaintenanceModel(settings)
    model.train(X_train, y_train)

    log.info("Scoring the model on the test rows")
    scores = model.evaluate(X_test, y_test)
    log.info("Test scores: precision %.3f | recall %.3f | f1 %.3f | pr_auc %.3f | roc_auc %.3f",
             scores["precision"], scores["recall"], scores["f1"], scores["pr_auc"],
             scores["roc_auc"])
    log.info("Caught %d of %d maintenance cases (%d missed) with %d false alarms",
             scores["tp"], scores["tp"] + scores["fn"], scores["fn"], scores["fp"])

    model.save(output_dir)
    metrics = {
        "model": "HistGradientBoostingClassifier",
        "rows_used": len(X),
        "positive_rate": round(float(y.mean()), 4),
        "importance_filter": settings["feature_importance"]["apply_filter"],
        "selected_features": model.features,
        "dropped_features": [column for column in X.columns if column not in model.features],
        "best_params": model.best_params,
        "test_metrics": scores,
        "runtime_seconds": round(time.time() - start, 1),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Finished in %s. Files saved in %s",
             timedelta(seconds=int(time.time() - start)), output_dir.resolve())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    # CONFIG_PATH lets you point to another config file without changing the code.
    run(load_config(os.environ.get("CONFIG_PATH", "config.yaml")))