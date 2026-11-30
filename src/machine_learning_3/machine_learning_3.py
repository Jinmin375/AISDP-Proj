"""
Decision Tree model for the predictive-maintenance pipeline.

Why a Decision Tree (see README):
  * The EDA showed the target follows simple thresholds (90 C, 80 mm/s, ...),
    which is exactly what a tree learns.
  * A single tree is easy to explain: we can print its rules and compare them with
    the thresholds found in the EDA.
  * It is the building block of Random Forest, so it shows what ensembling adds.

This version deliberately does NOT use `predicted_remaining_life` or `machine_status`
(see `model.exclude_columns` in config_decision_tree.yaml): the tree learns from the
live sensor readings only, and every row (including machines already in failure) is kept.

What it does:
  1. loads the cleaned data and drops the excluded columns
  2. makes a stratified train/test split
  3. tunes a Decision Tree with stratified cross-validation (GridSearchCV)
  4. evaluates it on the held-out test set (recall, precision, F1, PR-AUC)
  5. measures which features matter most (tree importance + permutation importance)
  6. saves the model (.joblib and a PyTorch .pt export), metrics, learned rules and a
     feature-importance chart

Run from the project folder (the one that contains config.yaml):

    python src/machine_learning_3/machine_learning_3.py
    python src/machine_learning_3/machine_learning_3.py --no-tune     # skip tuning

Settings come from two files, so teammates do not have to edit the same file:
  * config.yaml                - shared (data paths, thresholds, imputation)
  * config_decision_tree.yaml  - this model only (split, tuning grid, excluded columns)

Packages are listed in requirements.txt (nothing is installed from inside this file).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# preprocessing.py lives in src/, one level above this folder.
_HERE = Path(__file__).resolve().parent
for _path in (_HERE, _HERE.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts to files; works without a screen (e.g. in Docker)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from preprocessing import load_config, load_data


class SensorFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Fill missing temperature and (optionally) add threshold flags.

    Same idea as FeatureEngineer in preprocessing.py, but it does not need
    predicted_remaining_life, so it still works when that column is excluded.
    The flags are switched on or off with `model.engineer_flags` in config_decision_tree.yaml;
    with flags off, the model sees only the raw sensor columns.
    """

    def __init__(self, config: dict):
        self.config = config

    def fit(self, X: pd.DataFrame, y=None):
        strategy = self.config["preprocessing"]["impute_strategy"]
        if strategy not in ("median", "mean"):
            raise ValueError(f"Unknown impute_strategy: {strategy!r} (use 'median' or 'mean')")
        # Learned from the TRAINING data only, then reused on the test data.
        self.temperature_fill_ = getattr(X["temperature"], strategy)()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "temperature_fill_"):
            raise RuntimeError("SensorFeatureEngineer must be fitted before transform().")
        t = self.config["preprocessing"]["thresholds"]
        X = X.copy()

        if self.config["model"].get("engineer_flags", True):
            # Flags are built BEFORE filling, so a missing temperature never counts as "too hot".
            X["temp_missing"] = X["temperature"].isna().astype(int)
            X["temp_over_90"] = (X["temperature"] > t["temperature_high"]).astype(int)
            X["vibration_over_80"] = (X["vibration"] > t["vibration_high"]).astype(int)

        X["temperature"] = X["temperature"].fillna(self.temperature_fill_)
        return X


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """Metrics that matter for an imbalanced target (accuracy alone is misleading)."""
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


def predict_with_pt(payload: dict, X_raw: pd.DataFrame) -> np.ndarray:
    """
    Predict using ONLY the contents of the exported .pt file (no scikit-learn model needed).

    Repeats what the pipeline does: add the threshold flags (if used), fill the missing temperature,
    then walk each row down the tree until it reaches a leaf.
    """
    X = X_raw.copy()
    if payload["engineer_flags"]:
        X["temp_missing"] = X["temperature"].isna().astype(int)
        X["temp_over_90"] = (X["temperature"] > payload["temperature_high"]).astype(int)
        X["vibration_over_80"] = (X["vibration"] > payload["vibration_high"]).astype(int)
    X["temperature"] = X["temperature"].fillna(payload["temperature_fill"])

    # scikit-learn compares float32 values against the stored thresholds.
    data = X[payload["feature_names"]].to_numpy(dtype=np.float32)
    left, right = payload["children_left"].numpy(), payload["children_right"].numpy()
    feature, threshold = payload["feature"].numpy(), payload["threshold"].numpy()
    leaf_class = payload["value"].numpy().argmax(axis=1)
    classes = payload["classes"].numpy()

    node = np.zeros(len(data), dtype=np.int64)
    is_leaf = left[node] == -1
    while not is_leaf.all():
        active = ~is_leaf
        go_left = data[active, feature[node[active]]] <= threshold[node[active]]
        node[active] = np.where(go_left, left[node[active]], right[node[active]])
        is_leaf = left[node] == -1
    return classes[leaf_class[node]]


class DecisionTreeTrainer:
    """Loads the data, tunes and trains a Decision Tree, evaluates it and saves it."""

    def __init__(self, config: dict):
        self.config = config
        self.model_cfg = config["model"]
        self.target = config["data"]["target"]
        self.seed = self.model_cfg["random_state"]
        self.pipeline_: Pipeline | None = None

    # ---------- data ----------
    def load_split_data(self):
        """Read the clean CSV, drop the excluded columns and make a stratified split."""
        df = load_data(self.config["data"]["clean_path"])
        excluded = [c for c in self.model_cfg["exclude_columns"] if c in df.columns]

        X = df.drop(columns=[self.target] + excluded)
        y = df[self.target]
        print(f"Excluded columns: {excluded}")
        print(f"Features used: {list(X.columns)}")

        return train_test_split(
            X, y, test_size=self.model_cfg["test_size"], stratify=y, random_state=self.seed
        )

    # ---------- model ----------
    def build_pipeline(self, **tree_params) -> Pipeline:
        """Feature engineering (median fill + flags) followed by the tree, in one pipeline."""
        return Pipeline(
            [
                ("features", SensorFeatureEngineer(self.config)),
                ("tree", DecisionTreeClassifier(random_state=self.seed, **tree_params)),
            ]
        )

    def fit(self, X_train, y_train, tune: bool = True) -> dict:
        """Train the tree, tuning hyperparameters with stratified cross-validation."""
        tuning = self.model_cfg["tuning"]
        if tune and tuning["enabled"]:
            grid = {f"tree__{name}": values for name, values in tuning["param_grid"].items()}
            cv = StratifiedKFold(self.model_cfg["cv_folds"], shuffle=True, random_state=self.seed)
            search = GridSearchCV(
                self.build_pipeline(), grid, scoring=tuning["scoring"], cv=cv, n_jobs=-1
            )
            search.fit(X_train, y_train)
            self.pipeline_ = search.best_estimator_
            best = {k.replace("tree__", ""): v for k, v in search.best_params_.items()}
            print(f"Best parameters ({tuning['scoring']} = {search.best_score_:.4f}): {best}")
            return {"best_params": best, "cv_score": round(float(search.best_score_), 4)}

        params = self.model_cfg["defaults"]
        self.pipeline_ = self.build_pipeline(**params).fit(X_train, y_train)
        print(f"Trained with default parameters: {params}")
        return {"best_params": params, "cv_score": None}

    # ---------- evaluation ----------
    def evaluate(self, X_test, y_test) -> dict:
        """Score the tree on the held-out test set."""
        pred = self.pipeline_.predict(X_test)
        score = self.pipeline_.predict_proba(X_test)[:, 1]
        return compute_metrics(y_test, pred, score)

    # ---------- feature importance ----------
    def feature_importance(self, X_test, y_test) -> dict:
        """
        Which features contribute most to the prediction?

        * tree importance        - how much each feature reduces impurity inside the tree.
                                   Includes the engineered flags. Fast, but computed on training data.
        * permutation importance - shuffle ONE original column in the test set and see how much the
                                   score drops. Measured on unseen data, so it is the more reliable one.
        """
        names = list(self.pipeline_.named_steps["features"].transform(X_test.head(5)).columns)
        tree_imp = pd.Series(
            self.pipeline_.named_steps["tree"].feature_importances_, index=names
        ).sort_values(ascending=False)

        cfg = self.model_cfg["importance"]
        result = permutation_importance(
            self.pipeline_, X_test, y_test, scoring=cfg["scoring"],
            n_repeats=cfg["n_repeats"], random_state=self.seed, n_jobs=-1,
        )
        perm = pd.DataFrame(
            {"importance_mean": result.importances_mean, "importance_std": result.importances_std},
            index=X_test.columns,
        ).sort_values("importance_mean", ascending=False)

        print("\nTree importance (share of the tree's splits):")
        print(tree_imp.round(4).to_string())
        print(f"\nPermutation importance (drop in {cfg['scoring']} when the column is shuffled):")
        print(perm.round(4).to_string())

        return {
            "tree_importance": {k: round(float(v), 4) for k, v in tree_imp.items()},
            "permutation_importance": {
                k: {"mean": round(float(r.importance_mean), 4), "std": round(float(r.importance_std), 4)}
                for k, r in perm.iterrows()
            },
            "_tree_series": tree_imp,
            "_perm_frame": perm,
        }

    def plot_importance(self, importance: dict, path: Path) -> None:
        """Bar charts of both importance measures (for the README / presentation)."""
        tree_imp, perm = importance["_tree_series"], importance["_perm_frame"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

        t = tree_imp.sort_values()
        axes[0].barh(t.index, t.values, color="#2a78d6")
        axes[0].set(title="Tree importance", xlabel="share of impurity reduction")

        p = perm.sort_values("importance_mean")
        axes[1].barh(p.index, p["importance_mean"], xerr=p["importance_std"], color="#eb6834")
        axes[1].set(title="Permutation importance (test set)",
                    xlabel=f"drop in {self.model_cfg['importance']['scoring']} when shuffled")
        for ax in axes:
            ax.grid(axis="y", visible=False)
        fig.suptitle("Which features matter most?", fontweight="bold")
        plt.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)

    def tree_rules(self, X_sample: pd.DataFrame) -> str:
        """Human-readable rules the tree learned (compare with EDA thresholds)."""
        names = list(self.pipeline_.named_steps["features"].transform(X_sample.head(5)).columns)
        return export_text(self.pipeline_.named_steps["tree"], feature_names=names)

    # ---------- .pt export ----------
    def export_pt(self, X_raw: pd.DataFrame, path: Path) -> dict:
        """
        Save the tree as a PyTorch .pt file.

        A Decision Tree has no weights. What it learns is its structure, so the file holds:
          * the tree arrays (which feature each node splits on, the threshold, the child nodes,
            and the class values at each node), stored as tensors
          * what is needed to prepare new data: feature names, whether flags are used, the
            temperature fill value learned on the training data, and the flag thresholds
        Load it with:  payload = torch.load("decision_tree.pt")  and use predict_with_pt().
        """
        import torch  # imported here so the rest of the script works without PyTorch

        features = self.pipeline_.named_steps["features"]
        tree = self.pipeline_.named_steps["tree"]
        t = self.config["preprocessing"]["thresholds"]
        payload = {
            "model_type": "decision_tree",
            "children_left": torch.tensor(tree.tree_.children_left, dtype=torch.long),
            "children_right": torch.tensor(tree.tree_.children_right, dtype=torch.long),
            "feature": torch.tensor(tree.tree_.feature, dtype=torch.long),
            "threshold": torch.tensor(tree.tree_.threshold, dtype=torch.float64),
            "value": torch.tensor(tree.tree_.value[:, 0, :], dtype=torch.float64),
            "classes": torch.tensor(tree.classes_, dtype=torch.long),
            "feature_names": list(features.transform(X_raw.head(5)).columns),
            "input_columns": list(X_raw.columns),
            "engineer_flags": bool(self.model_cfg.get("engineer_flags", True)),
            "temperature_fill": float(features.temperature_fill_),
            "temperature_high": float(t["temperature_high"]),
            "vibration_high": float(t["vibration_high"]),
        }
        torch.save(payload, path)
        return payload

    def check_pt(self, path: Path, X_test: pd.DataFrame) -> bool:
        """Reload the .pt file and confirm it gives exactly the same predictions as the model."""
        import torch

        payload = torch.load(path, weights_only=True)
        same = bool((predict_with_pt(payload, X_test) == self.pipeline_.predict(X_test)).all())
        print(f".pt file reloaded - predictions match the scikit-learn model: {same}")
        return same

    # ---------- saving ----------
    def save(self, results: dict, rules: str, importance: dict, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Path:
        out_dir = Path(self.model_cfg["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline_, out_dir / "decision_tree.joblib")
        (out_dir / "decision_tree_metrics.json").write_text(json.dumps(results, indent=2))
        (out_dir / "decision_tree_rules.txt").write_text(rules)
        self.plot_importance(importance, out_dir / "decision_tree_feature_importance.png")
        if self.model_cfg.get("export_pt", True):
            pt_path = out_dir / "decision_tree.pt"
            self.export_pt(X_train, pt_path)
            self.check_pt(pt_path, X_test)
        return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Decision Tree model.")
    parser.add_argument("--config", default="config.yaml", help="Shared YAML config file.")
    parser.add_argument("--model-config", default="config_decision_tree.yaml",
                        help="YAML file with this model's own settings.")
    parser.add_argument("--no-tune", action="store_true", help="Skip tuning, use config defaults.")
    args = parser.parse_args()

    # Shared settings first, then this model's own "model:" section on top.
    config = {**load_config(args.config), **load_config(args.model_config)}
    trainer = DecisionTreeTrainer(config)
    X_train, X_test, y_train, y_test = trainer.load_split_data()
    print(f"Train rows: {len(X_train):,}   Test rows: {len(X_test):,}")

    results = trainer.fit(X_train, y_train, tune=not args.no_tune)
    results["test_metrics"] = trainer.evaluate(X_test, y_test)
    print("\nTest metrics\n  " + "  ".join(f"{k}={v}" for k, v in results["test_metrics"].items()))

    importance = trainer.feature_importance(X_test, y_test)
    results["feature_importance"] = {
        "tree_importance": importance["tree_importance"],
        "permutation_importance": importance["permutation_importance"],
    }

    out_dir = trainer.save(results, trainer.tree_rules(X_train), importance, X_train, X_test)
    print(f"\nSaved model (.joblib and .pt), metrics, tree rules and importance chart to {out_dir}/")


if __name__ == "__main__":
    main()
