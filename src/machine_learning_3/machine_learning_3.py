"""
Decision Tree model: predict maintenance_required from the 5 sensor readings.

Why a Decision Tree: the EDA showed the target follows simple thresholds (temperature > 90,
vibration > 80), which is exactly what a tree learns, and a single tree is easy to explain.

The steps, in order (each one is a small function below):
  1. load_clean_data - the team's clean_data(): removes machines already in failure, keeps 5 sensors
  2. split           - 80% train / 20% test (the test rows are never used for training or tuning)
  3. build_model     - FeatureEngineer (fill missing temperature + flags) -> Decision Tree
  4. tune            - try every setting in config.yaml with cross-validation, keep the best one
  5. evaluate        - recall, precision, F1 and PR-AUC on the unseen test rows
  6. explain / save  - feature importance, the tree's rules, and the saved model files

The tree gives every reading a probability of needing maintenance. We raise an alert when that
probability is at least evaluation.threshold in config.yaml - one threshold shared by all models.

Run from the project folder (the one that contains config.yaml):
    python src/machine_learning_3/machine_learning_3.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/preprocessing.py

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts without a screen (needed inside Docker)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from preprocessing import FeatureEngineer, clean_data, load_config, load_data


def load_clean_data(config):
    """Load the raw CSV and clean it with the team's code. Returns the features X and the target y."""
    raw = load_data(config["data"]["raw_path"])
    df = clean_data(raw, config)
    print(f"Rows: {len(raw):,} raw -> {len(df):,} after cleaning")
    target = config["data"]["target"]
    return df.drop(columns=target), df[target]


def build_model(config, seed):
    """FeatureEngineer and the tree in one pipeline, so the fill value is learned from training data only."""
    return Pipeline([
        ("features", FeatureEngineer(config)),
        ("tree", DecisionTreeClassifier(random_state=seed)),
    ])


def tune(model, X_train, y_train, cfg, folds, threshold):
    """
    Try every combination in param_grid with cross-validation and keep the best one.
    "Best" = the highest F1 when a row is flagged at the shared threshold.
    """
    def score(estimator, X, y):
        return f1_score(y, estimator.predict_proba(X)[:, 1] >= threshold)

    grid = {f"tree__{name}": values for name, values in cfg["param_grid"].items()}
    search = GridSearchCV(model, grid, cv=folds, scoring=score, n_jobs=-1, verbose=1)
    search.fit(X_train, y_train)
    best = {k.replace("tree__", ""): v for k, v in search.best_params_.items()}
    print(f"Best settings (cross-validated F1 at threshold {threshold} = {search.best_score_:.4f}): {best}")
    return search


def tuning_table(search):
    """One row per combination that was tried, best first."""
    results = search.cv_results_
    table = pd.DataFrame(results["params"]).rename(columns=lambda c: c.replace("tree__", ""))
    table = table.astype(object).fillna("none")
    table.insert(0, "rank", results["rank_test_score"])
    table["f1"] = results["mean_test_score"].round(4)
    return table.sort_values("rank", kind="stable").reset_index(drop=True)


def evaluate(model, X_test, y_test, threshold):
    """Score the model on rows it has never seen, raising an alert when probability >= threshold."""
    probability = model.predict_proba(X_test)[:, 1]
    alert = probability >= threshold
    return {
        "threshold": threshold,
        "recall": round(recall_score(y_test, alert), 4),        # share of real failures we caught
        "precision": round(precision_score(y_test, alert), 4),  # share of alerts that were real
        "f1": round(f1_score(y_test, alert), 4),                # balance of the two
        "pr_auc": round(average_precision_score(y_test, probability), 4),  # quality at every cut-off
    }


def explain(model, X_test, chart_path):
    """Which features matter most (saved as a chart), and the rules the tree learned."""
    tree = model.named_steps["tree"]
    names = list(model.named_steps["features"].transform(X_test.head()).columns)  # 5 sensors + 3 flags

    # Built into the tree: how much each feature reduced impurity while the tree was built.
    importance = pd.Series(tree.feature_importances_, index=names).sort_values()
    print("\nFeature importance:\n" + importance.sort_values(ascending=False).round(4).to_string())

    fig, ax = plt.subplots(figsize=(7, 4))
    importance.plot.barh(ax=ax, title="Which features matter most?")
    plt.tight_layout()
    fig.savefig(chart_path, dpi=130)
    return export_text(tree, feature_names=names)


def export_pt(model, X_train, config, threshold, path):
    """
    Save the tree as a PyTorch .pt file.

    A Decision Tree has no weights. What it learns is its structure: for every node, which feature it
    splits on, the threshold, and which node to go to next. We store those arrays as tensors, together
    with what is needed to prepare new data (the temperature fill value and the flag thresholds) and the
    shared threshold (raise an alert when the leaf's share of maintenance cases is at least this).
    """
    import torch  # only needed here, so the rest of the script runs without PyTorch

    features, tree = model.named_steps["features"], model.named_steps["tree"]
    thresholds = config["preprocessing"]["thresholds"]
    payload = {
        "children_left": torch.tensor(tree.tree_.children_left, dtype=torch.long),
        "children_right": torch.tensor(tree.tree_.children_right, dtype=torch.long),
        "feature": torch.tensor(tree.tree_.feature, dtype=torch.long),
        "threshold": torch.tensor(tree.tree_.threshold, dtype=torch.float64),
        "value": torch.tensor(tree.tree_.value[:, 0, :], dtype=torch.float64),
        "classes": torch.tensor(tree.classes_, dtype=torch.long),
        "feature_names": list(features.transform(X_train.head()).columns),
        "temperature_fill": float(features.temperature_fill_),
        "temperature_high": float(thresholds["temperature_high"]),
        "vibration_high": float(thresholds["vibration_high"]),
        "alert_threshold": float(threshold),
    }
    torch.save(payload, path)


def main():
    config = load_config("config.yaml")
    cfg = config["decision_tree"]
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    X, y = load_clean_data(config)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], stratify=y, random_state=cfg["random_state"])
    print(f"Train rows: {len(X_train):,}   Test rows: {len(X_test):,}")

    folds = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["random_state"])
    threshold = config["evaluation"]["threshold"]               # the same decision threshold for every model
    search = tune(build_model(config, cfg["random_state"]), X_train, y_train, cfg, folds, threshold)
    model = search.best_estimator_

    print("\nTest results at the shared threshold:", evaluate(model, X_test, y_test, threshold))

    rules = explain(model, X_test, out / "decision_tree_feature_importance.png")

    joblib.dump({"model": model, "threshold": threshold}, out / "decision_tree.joblib")   # reload with joblib.load: use ["model"], ["threshold"]
    tuning_table(search).to_csv(out / "decision_tree_tuning_results.csv", index=False, encoding="utf-8-sig")
    (out / "decision_tree_rules.txt").write_text(rules)
    if cfg["export_pt"]:
        export_pt(model, X_train, config, threshold, out / "decision_tree.pt")
    print(f"\nSaved the model, results and charts to {out}/")


if __name__ == "__main__":
    main()