"""
Random Forest model for the predictive-maintenance pipeline.

Why a Random Forest (see README):
  * The EDA showed the target follows thresholds (90 C, 80 mm/s). Every tree in the forest
    learns threshold rules like these, the same way the single decision tree does.
  * A forest is many trees, each trained on a different random sample of rows and columns,
    voting together. That makes it more stable and less likely to overfit than one tree.
  * It needs no scaling and is not affected by outliers (both found in the EDA).
  * It reports which features matter most, which the problem statement asks for.

Data preparation is the team's shared code in src/preprocessing.py (nothing is duplicated here):
clean_data() takes the absolute value of vibration, removes machines already in failure (when
`preprocessing.remove_failed_machines` is true) and keeps only the 5 sensor columns plus the
target. FeatureEngineer then fills the missing temperature and adds the threshold flags, inside
the model pipeline, so it learns the fill value from the training data only.

What it does:
  1. loads the raw readings and cleans them with the team's clean_data()
  2. makes a stratified train/test split (same size and seed as the other models)
  3. tunes the forest with stratified cross-validation (random search or grid search) and
     saves a table of every combination that was tried
  4. evaluates it on the held-out test set (recall, precision, F1, PR-AUC), and also over many
     different splits (repeated cross-validation) to show the result is stable
  5. measures which features matter most (forest importance + permutation importance)
  6. saves the model, metrics, tuning table, a feature-importance chart and a confusion matrix

Run from the project folder (the one that contains config.yaml):

    python src/machine_learning_2/machine_learning_2.py
    python src/machine_learning_2/machine_learning_2.py --no-tune     # skip tuning (faster)

All settings are in config.yaml: the shared sections (data, preprocessing) and this model's
own `random_forest:` section (split, tuning, repeated CV, importance, output folder).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import timedelta
from pathlib import Path

# preprocessing.py lives in src/, one level above this folder.
_HERE = Path(__file__).resolve().parent
for _path in (_HERE, _HERE.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import joblib
import matplotlib

matplotlib.use("Agg")  # Draw charts straight to files; there is no screen inside Docker.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from preprocessing import FeatureEngineer, clean_data, load_config, load_data

# Name of this model's section in config.yaml (each teammate uses their own section name).
CONFIG_SECTION = "random_forest"
# Settings this script reads from its section. Checked at start-up so a typo fails fast.
REQUIRED_SETTINGS = ["test_size", "random_state", "cv_folds", "n_jobs", "tuning",
                     "repeated_cv", "defaults", "importance", "output_dir"]
log = logging.getLogger(__name__)


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """
    Score predictions with metrics that suit an imbalanced target.

    Accuracy alone is misleading here: a model that never flags a machine would still be
    about 80% accurate, so recall, precision, F1 and PR-AUC are reported instead.

    Args:
        y_true (array-like): The true 0/1 maintenance flags.
        y_pred (array-like): The predicted 0/1 flags.
        y_score (array-like, optional): Predicted probability of needing maintenance,
            used for PR-AUC. Leave out to skip PR-AUC.

    Returns:
        dict: recall, precision, f1 (and pr_auc), rounded to 4 decimals, plus the four
            confusion-matrix counts.

    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }
    if y_score is not None:
        metrics["pr_auc"] = average_precision_score(y_true, y_score)
    return {k: round(float(v), 4) if isinstance(v, float) else v for k, v in metrics.items()}


def get_scoring(name: str):
    """
    Turn a metric name from config.yaml into something scikit-learn can score with.

    Args:
        name (str): A scikit-learn scoring name, or "f2" (F-beta with beta=2, which counts
            recall twice as much as precision).

    Returns:
        str | callable: The scoring name, or a scorer object for "f2".

    """
    return make_scorer(fbeta_score, beta=2) if name == "f2" else name


class RandomForestTrainer:
    """
    Loads the data, tunes and trains a Random Forest, evaluates it and saves it.

    Create it with the loaded config, then call load_split_data(), fit(), evaluate(),
    repeated_cv(), feature_importance() and save().
    """

    def __init__(self, config: dict) -> None:
        """
        Store the settings and check that this model's section is complete. Nothing is trained yet.

        Args:
            config (dict): The whole config.yaml, as returned by load_config().

        Raises:
            KeyError: If the `random_forest` section or one of its settings is missing.

        """
        if CONFIG_SECTION not in config:
            raise KeyError(f"config.yaml has no '{CONFIG_SECTION}' section.")
        missing = [key for key in REQUIRED_SETTINGS if key not in config[CONFIG_SECTION]]
        if missing:
            raise KeyError(f"config.yaml: '{CONFIG_SECTION}' is missing {missing}.")

        self.config = config                          # attribute: the whole config.yaml
        self.model_cfg = config[CONFIG_SECTION]       # attribute: this model's own settings
        self.target = config["data"]["target"]        # attribute: name of the target column
        self.seed = self.model_cfg["random_state"]    # attribute: seed for every random step
        self.pipeline_: Pipeline | None = None        # attribute: FeatureEngineer + forest, once fitted
        self.tuning_table_: pd.DataFrame | None = None  # attribute: every combination tried while tuning

    # ---------- data ----------
    def load_split_data(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Load the raw CSV, clean it with the team's clean_data() and make a stratified split.

        Returns:
            tuple: X_train, X_test, y_train, y_test. stratify keeps the share of maintenance
                cases the same in the training and the test rows.

        """
        raw = load_data(self.config["data"]["raw_path"])
        df = clean_data(raw, self.config)

        removing = self.config["preprocessing"]["remove_failed_machines"]
        log.info("Raw rows: %d, after clean_data: %d (remove_failed_machines = %s)",
                 len(raw), len(df), removing)
        if not removing:
            log.warning("Machines already in failure are still in the data. They look normal on every "
                        "sensor, so recall will be much lower than with remove_failed_machines = true.")

        X = df.drop(columns=[self.target])
        y = df[self.target]
        log.info("Columns given to the model: %s", list(X.columns))
        return train_test_split(
            X, y, test_size=self.model_cfg["test_size"], stratify=y, random_state=self.seed
        )

    # ---------- model ----------
    def build_pipeline(self, **forest_params) -> Pipeline:
        """
        Chain the team's FeatureEngineer and a Random Forest into one pipeline.

        Putting the feature step inside the pipeline means cross-validation re-learns the
        temperature fill value on each training fold, so no test row leaks into it.

        Args:
            **forest_params: Hyper-parameters passed to RandomForestClassifier.

        Returns:
            Pipeline: An unfitted pipeline.

        """
        return Pipeline(
            [
                ("features", FeatureEngineer(self.config)),
                ("forest", RandomForestClassifier(
                    random_state=self.seed, n_jobs=self.model_cfg["n_jobs"], **forest_params)),
            ]
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, tune: bool = True) -> dict:
        """
        Train the forest, tuning its hyper-parameters with stratified cross-validation.

        Args:
            X_train (pd.DataFrame): Sensor columns of the training rows.
            y_train (pd.Series): 0/1 maintenance flag of the training rows.
            tune (bool): False skips tuning and trains once with `defaults` from config.yaml.

        Returns:
            dict: The chosen hyper-parameters, their cross-validation score and how many
                combinations were tried.

        """
        tuning = self.model_cfg["tuning"]
        if not (tune and tuning["enabled"]):
            params = self.model_cfg["defaults"]
            self.pipeline_ = self.build_pipeline(**params).fit(X_train, y_train)
            log.info("Trained with default parameters: %s", params)
            return {"best_params": params, "cv_score": None}

        search = self._make_search()
        start = time.time()
        search.fit(X_train, y_train)
        self.pipeline_ = search.best_estimator_
        self.tuning_table_ = self._tuning_table(search.cv_results_)

        best = {k.replace("forest__", ""): v for k, v in search.best_params_.items()}
        log.info("Tried %d combinations in %s. Best %s = %.4f with %s",
                 len(self.tuning_table_), timedelta(seconds=int(time.time() - start)),
                 tuning["scoring"], search.best_score_, best)
        return {"best_params": best, "cv_score": round(float(search.best_score_), 4),
                "combinations_tried": int(len(self.tuning_table_))}

    def _make_search(self) -> GridSearchCV | RandomizedSearchCV:
        """
        Build the hyper-parameter search described in config.yaml.

        Every combination is scored on recall, precision and F1 so the results table is
        informative; the metric named in `tuning.scoring` ("selected") decides the winner.

        Returns:
            GridSearchCV | RandomizedSearchCV: The search, ready to fit.

        """
        tuning = self.model_cfg["tuning"]
        grid = {f"forest__{name}": values for name, values in tuning["param_grid"].items()}
        cv = StratifiedKFold(self.model_cfg["cv_folds"], shuffle=True, random_state=self.seed)
        scorers = {"selected": get_scoring(tuning["scoring"]),
                   "recall": "recall", "precision": "precision", "f1": "f1"}
        # The forest already uses every core, so the search itself runs one fit at a time.
        common = dict(scoring=scorers, refit="selected", cv=cv, n_jobs=1)

        if tuning["search"] == "random":
            log.info("Random search: %d of %d combinations, %d folds each",
                     tuning["n_iter"], len(ParameterGrid(grid)), self.model_cfg["cv_folds"])
            return RandomizedSearchCV(self.build_pipeline(), grid, n_iter=tuning["n_iter"],
                                      random_state=self.seed, **common)
        if tuning["search"] == "grid":
            log.info("Grid search: all %d combinations, %d folds each",
                     len(ParameterGrid(grid)), self.model_cfg["cv_folds"])
            return GridSearchCV(self.build_pipeline(), grid, **common)
        raise ValueError(f"tuning.search must be 'random' or 'grid', not {tuning['search']!r}.")

    @staticmethod
    def _tuning_table(cv_results: dict) -> pd.DataFrame:
        """
        Turn scikit-learn's search results into one readable row per combination, best first.

        Args:
            cv_results (dict): The `cv_results_` of a fitted search.

        Returns:
            pd.DataFrame: rank, the settings, mean/std of recall, precision and F1, and fit time.

        """
        def tidy(value):
            """Show settings as plain text: None -> "none", 10.0 -> 10."""
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return "none"
            return int(value) if isinstance(value, float) and value.is_integer() else value

        table = pd.DataFrame(cv_results["params"]).rename(columns=lambda c: c.replace("forest__", ""))
        table = table.astype(object).apply(lambda column: column.map(tidy))
        table.insert(0, "rank", cv_results["rank_test_selected"])
        for metric in ("recall", "precision", "f1"):
            table[f"{metric}_mean"] = cv_results[f"mean_test_{metric}"].round(4)
            table[f"{metric}_std"] = cv_results[f"std_test_{metric}"].round(4)
        table["fit_time_sec"] = cv_results["mean_fit_time"].round(2)
        return table.sort_values(["rank", "recall_mean"], ascending=[True, False]).reset_index(drop=True)

    # ---------- evaluation ----------
    def _require_fitted(self) -> None:
        """Stop with a clear message if a method needs the trained model before fit() ran."""
        if self.pipeline_ is None:
            raise RuntimeError("The model is not trained yet. Call fit() first.")

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Score the trained forest on rows it has never seen.

        Args:
            X_test (pd.DataFrame): Sensor columns of the test rows.
            y_test (pd.Series): The true 0/1 maintenance flags.

        Returns:
            dict: The metrics from compute_metrics().

        """
        self._require_fitted()
        predicted = self.pipeline_.predict(X_test)
        probability = self.pipeline_.predict_proba(X_test)[:, 1]
        return compute_metrics(y_test, predicted, probability)

    def repeated_cv(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Re-test the chosen settings on many different train/test splits.

        One test split can be lucky or unlucky. Averaging over several splits shows how
        stable the scores really are (mean +/- standard deviation).

        Args:
            X (pd.DataFrame): Sensor columns of every row (train and test together).
            y (pd.Series): 0/1 maintenance flag of every row.

        Returns:
            dict: Mean and standard deviation of recall, precision and F1, or {} when
                repeated_cv is switched off in config.yaml.

        """
        self._require_fitted()
        cfg = self.model_cfg["repeated_cv"]
        if not cfg["enabled"]:
            return {}

        log.info("Repeated cross-validation: %d folds x %d repeats", cfg["n_splits"], cfg["n_repeats"])
        cv = RepeatedStratifiedKFold(n_splits=cfg["n_splits"], n_repeats=cfg["n_repeats"],
                                     random_state=self.seed)
        scores = cross_validate(clone(self.pipeline_), X, y, cv=cv, n_jobs=1,
                                scoring=["recall", "precision", "f1"])
        result = {m: {"mean": round(float(scores[f"test_{m}"].mean()), 4),
                      "std": round(float(scores[f"test_{m}"].std()), 4)}
                  for m in ("recall", "precision", "f1")}
        for metric, value in result.items():
            log.info("  %s: %.4f +/- %.4f", metric, value["mean"], value["std"])
        return result

    # ---------- feature importance ----------
    def feature_importance(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Measure which features contribute most to the prediction, in two ways.

        * forest importance      - how much each feature reduces impurity, averaged over every
                                   tree. Includes the engineered flags. Fast, but measured on
                                   the training data.
        * permutation importance - shuffle ONE original column in the test set and see how much
                                   the score drops. Measured on unseen data, so it is the more
                                   reliable of the two.

        Args:
            X_test (pd.DataFrame): Sensor columns of the test rows.
            y_test (pd.Series): The true 0/1 maintenance flags.

        Returns:
            dict: "forest" (pd.Series) and "permutation" (pd.DataFrame with mean and std).

        """
        self._require_fitted()
        names = self.pipeline_.named_steps["features"].transform(X_test.head(5)).columns
        forest_imp = pd.Series(
            self.pipeline_.named_steps["forest"].feature_importances_, index=names
        ).sort_values(ascending=False)

        cfg = self.model_cfg["importance"]
        result = permutation_importance(
            self.pipeline_, X_test, y_test, scoring=get_scoring(cfg["scoring"]),
            n_repeats=cfg["n_repeats"], random_state=self.seed, n_jobs=1,
        )
        perm = pd.DataFrame(
            {"importance_mean": result.importances_mean, "importance_std": result.importances_std},
            index=X_test.columns,
        ).sort_values("importance_mean", ascending=False)

        log.info("Forest importance (share of impurity reduction):\n%s",
                 forest_imp.round(4).to_string())
        log.info("Permutation importance (drop in %s when the column is shuffled):\n%s",
                 cfg["scoring"], perm.round(4).to_string())
        return {"forest": forest_imp, "permutation": perm}

    # ---------- charts ----------
    def plot_importance(self, importance: dict, path: Path) -> None:
        """
        Draw both importance measures side by side and save the chart.

        Args:
            importance (dict): The result of feature_importance().
            path (Path): Where to save the PNG file.

        """
        forest_imp = importance["forest"].sort_values()
        perm = importance["permutation"].sort_values("importance_mean")
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.2))

        axes[0].barh(forest_imp.index, forest_imp.values, color="#2a78d6")
        axes[0].set(title="Forest importance", xlabel="share of impurity reduction")
        axes[1].barh(perm.index, perm["importance_mean"], xerr=perm["importance_std"],
                     color="#eb6834", capsize=3)
        axes[1].set(title="Permutation importance (test set)",
                    xlabel=f"drop in {self.model_cfg['importance']['scoring']} when shuffled")
        for axis in axes:
            axis.grid(axis="y", visible=False)
        figure.suptitle("Random Forest — which features matter most?", fontweight="bold")
        figure.tight_layout()
        figure.savefig(path, dpi=130)
        plt.close(figure)

    def plot_confusion_matrix(self, X_test: pd.DataFrame, y_test: pd.Series, path: Path) -> None:
        """
        Draw the confusion matrix of the test set (where the model is right and wrong).

        Args:
            X_test (pd.DataFrame): Sensor columns of the test rows.
            y_test (pd.Series): The true 0/1 maintenance flags.
            path (Path): Where to save the PNG file.

        """
        self._require_fitted()
        figure, axis = plt.subplots(figsize=(4.8, 4.2))
        ConfusionMatrixDisplay.from_predictions(
            y_test, self.pipeline_.predict(X_test), display_labels=["no maintenance", "maintenance"],
            cmap="Blues", colorbar=False, values_format=",", ax=axis,
        )
        axis.set_title("Random Forest — test set", fontweight="bold")
        figure.tight_layout()
        figure.savefig(path, dpi=130)
        plt.close(figure)

    # ---------- saving ----------
    def save(self, results: dict, importance: dict, X_test: pd.DataFrame, y_test: pd.Series) -> Path:
        """
        Write the model and the files that explain it into the output folder.

        Args:
            results (dict): Settings, scores and importance to store in the metrics file.
            importance (dict): The result of feature_importance(), for the chart.
            X_test (pd.DataFrame): Sensor columns of the test rows, for the confusion matrix.
            y_test (pd.Series): The true 0/1 maintenance flags, for the confusion matrix.

        Returns:
            Path: The folder the files were written to.

        """
        self._require_fitted()
        out_dir = Path(self.model_cfg["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save the model first, so a problem with the other files can never lose it.
        joblib.dump(self.pipeline_, out_dir / "random_forest.joblib")
        (out_dir / "random_forest_metrics.json").write_text(json.dumps(results, indent=2))
        if self.tuning_table_ is not None:
            self.tuning_table_.to_csv(out_dir / "random_forest_tuning_results.csv", index=False,
                                      encoding="utf-8-sig")
        self.plot_importance(importance, out_dir / "random_forest_feature_importance.png")
        self.plot_confusion_matrix(X_test, y_test, out_dir / "random_forest_confusion_matrix.png")
        return out_dir


def main() -> None:
    """Run the whole Random Forest pipeline: load, train, test, explain and save."""
    parser = argparse.ArgumentParser(description="Train the Random Forest model.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    parser.add_argument("--no-tune", action="store_true", help="Skip tuning, use config defaults.")
    args = parser.parse_args()

    start = time.time()
    trainer = RandomForestTrainer(load_config(args.config))
    X_train, X_test, y_train, y_test = trainer.load_split_data()
    log.info("Train rows: %d, test rows: %d", len(X_train), len(X_test))

    results = trainer.fit(X_train, y_train, tune=not args.no_tune)
    results["test_metrics"] = trainer.evaluate(X_test, y_test)
    log.info("Test metrics: %s", "  ".join(f"{k}={v}" for k, v in results["test_metrics"].items()))

    results["repeated_cv"] = trainer.repeated_cv(pd.concat([X_train, X_test]),
                                                 pd.concat([y_train, y_test]))

    importance = trainer.feature_importance(X_test, y_test)
    results["feature_importance"] = {
        "forest_importance": {k: round(float(v), 4) for k, v in importance["forest"].items()},
        "permutation_importance": {
            k: {"mean": round(float(r.importance_mean), 4), "std": round(float(r.importance_std), 4)}
            for k, r in importance["permutation"].iterrows()
        },
    }
    results["runtime_seconds"] = round(time.time() - start, 1)

    out_dir = trainer.save(results, importance, X_test, y_test)
    log.info("Finished in %s. Saved model, metrics, tuning table, importance chart and "
             "confusion matrix to %s/", timedelta(seconds=int(time.time() - start)), out_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    main()
