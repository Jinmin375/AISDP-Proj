"""
Decision Tree model: predict maintenance_required (does this machine need maintenance?).

Why a Decision Tree: the EDA showed the target follows simple thresholds (temperature > 90,
vibration > 80), which is exactly what a tree learns, and a single tree is easy to explain.

The steps (see main() at the bottom, it reads top to bottom):
  1. Load     - clean the data; keep the 5 sensors (+ machine_status if tree_on_failed is true)
  2. Split    - by time: first 80% of the timeline trains, the LAST 20% tests
  3. Tune     - try every setting in config.yaml with time-ordered cross-validation
  4. Test     - score the best tree once on the unseen test rows
  5. Check    - train recall vs cross-validation recall (overfitting check)
  6. Save     - model, rules, importance chart, metrics.json, tuning table

A reading is flagged "needs maintenance" when the tree's probability is at least
evaluation.threshold in config.yaml (one threshold shared by all models).

Run from the project folder (the one that contains config.yaml):
    python src/machine_learning_3/machine_learning_3.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/preprocessing.py

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts without a screen (needed inside Docker)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from preprocessing import FeatureEngineer, clean_data, load_config, load_data, split_failed_machines


def load_clean_data(config):
    """
    Read the raw CSV, clean it with the team's code and choose the columns the tree trains on.

    tree_on_failed false: machines already in failure are left out and X holds the 5 sensors only.
    tree_on_failed true:  they are kept and machine_status is added, so the tree learns the rule
                          "failed machine -> maintenance" by itself.

    Args:
        config (dict): The loaded config.yaml.

    Returns:
        tuple: X (pd.DataFrame, the feature columns) and y (pd.Series, 0/1 maintenance_required),
            both in time order. Missing temperatures are still empty; FeatureEngineer fills them later.
    """
    df = clean_data(load_data(config["data"]["raw_path"]), config)   # every row, sorted by time
    columns = list(config["data"]["sensor_columns"])
    if config["decision_tree"]["tree_on_failed"]:
        columns.append("machine_status")
    else:
        df, _ = split_failed_machines(df, config)   # drops the failed rows; "_" ignores the failed rows we do not need
    print(f"Using {len(df):,} rows and these columns: {columns}")
    return df[columns], df[config["data"]["target"]]


def time_split(X, y, test_size):
    """
    Split by time: the first rows train the model and the LAST rows test it.

    A real model predicts the future, so it must be tested on readings that come after the ones it
    learned from. A random split would let it "peek" at the future.

    Args:
        X (pd.DataFrame): Feature columns, already in time order.
        y (pd.Series): The target, in the same order.
        test_size (float): Share of the LAST rows kept for the test, e.g. 0.2.

    Returns:
        tuple: X_train, X_test, y_train, y_test.
    """
    cut = int(len(X) * (1 - test_size))   # row number where the test part starts, e.g. 80,000 of 100,000
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]   # iloc picks rows by position


def flagged(model, X, threshold):
    """
    Decide which rows the tree flags as "needs maintenance".

    The tree gives each row a probability (the share of similar training rows that needed maintenance).
    A row is flagged when that probability is at least the shared threshold from config.yaml.

    Args:
        model: The fitted pipeline (FeatureEngineer + tree).
        X (pd.DataFrame): Rows to judge.
        threshold (float): Flag a row when its probability is at least this, e.g. 0.5.

    Returns:
        np.ndarray: One True/False per row, True = needs maintenance.
    """
    return model.predict_proba(X)[:, 1] >= threshold   # column 1 = probability of "needs maintenance"


def tuning_score(objective, threshold):
    """
    Build the scoring function that GridSearchCV uses to pick the best tree.

    The score is recall (share of real cases caught) minus a penalty when precision (share of alerts
    that were real) falls below objective.min_precision. So the tree is rewarded for catching cases,
    but not by raising false alarms. The penalty is 0 while precision stays high enough.

    Args:
        objective (dict): min_precision and penalty_weight, from config.yaml.
        threshold (float): The shared decision threshold.

    Returns:
        function: score(model, X, y) that returns one number; higher is better.
    """
    def score(model, X, y):
        alert = flagged(model, X, threshold)
        recall = recall_score(y, alert, zero_division=0)        # zero_division=0: score 0 instead of an error
        precision = precision_score(y, alert, zero_division=0)  # when nothing is flagged
        shortfall = max(0.0, objective["min_precision"] - precision)   # how far precision is below the floor
        return recall - objective["penalty_weight"] * shortfall
    return score


def recall_at(threshold):
    """
    Build a scorer that returns recall at the shared threshold (used by the overfitting check).

    Args:
        threshold (float): The shared decision threshold.

    Returns:
        function: scorer(model, X, y) that returns recall, the share of real maintenance cases caught.
    """
    return lambda model, X, y: recall_score(y, flagged(model, X, threshold), zero_division=0)


def check_overfitting(model, X_train, y_train, folds, limits, threshold):
    """
    Compare recall on the training rows with recall in cross-validation.

    Training recall far above cross-validation recall means the tree memorised the training rows
    (overfitting). Low recall on both means it is too simple (underfitting). Close and high is a good fit.

    Args:
        model: The fitted pipeline.
        X_train, y_train: The training rows and their target.
        folds: The time-ordered cross-validation splitter.
        limits (dict): max_gap (largest allowed difference) and min_recall, from config.yaml.
        threshold (float): The shared decision threshold.

    Returns:
        dict: train_recall, cv_recall and a verdict in words. The verdict is also printed.
    """
    train_recall = recall_at(threshold)(model, X_train, y_train)    # recall on rows the tree learned from
    # cross_val_score re-trains the tree on each fold and scores it on rows it did not train on
    cv_recall = cross_val_score(model, X_train, y_train, cv=folds, scoring=recall_at(threshold)).mean()
    if train_recall - cv_recall > limits["max_gap"]:
        verdict = "overfitting: training recall is much higher than cross-validation recall"
    elif train_recall < limits["min_recall"]:
        verdict = "underfitting: recall is low even on the training rows"
    else:
        verdict = "good fit: training and cross-validation recall are close and high enough"
    print(f"Recall: train {train_recall:.3f} | cross-validation {cv_recall:.3f} -> {verdict}")
    return {"train_recall": round(train_recall, 4), "cv_recall": round(cv_recall, 4), "verdict": verdict}


def export_pt(model, X_train, config, threshold, path):
    """
    Save the tree as a PyTorch .pt file, which predict.py reads.

    A Decision Tree has no weights. What it learns is its structure: for every node, which feature it
    splits on, the threshold, and which node to go to next. We store those arrays as tensors, together
    with what is needed to prepare new data (the temperature fill value and the flag thresholds).

    Args:
        model: The fitted pipeline (FeatureEngineer + tree).
        X_train (pd.DataFrame): Training rows, used only to read the final column names.
        config (dict): The loaded config.yaml (for the flag thresholds).
        threshold (float): The shared decision threshold, stored for reference.
        path (Path): Where to write decision_tree.pt.

    Returns:
        None. The file is written to `path`.
    """
    import torch  # only needed here, so the rest of the script runs without PyTorch

    features, tree = model.named_steps["features"], model.named_steps["tree"]
    limits = config["preprocessing"]["thresholds"]
    torch.save({
        # The tree is stored as parallel arrays: entry i describes node i. A node with
        # children_left == -1 is a leaf (it gives the answer instead of asking another question).
        "children_left": torch.tensor(tree.tree_.children_left, dtype=torch.long),    # node to go to if value <= threshold
        "children_right": torch.tensor(tree.tree_.children_right, dtype=torch.long),  # node to go to if value > threshold
        "feature": torch.tensor(tree.tree_.feature, dtype=torch.long),                # which column the node tests
        "threshold": torch.tensor(tree.tree_.threshold, dtype=torch.float64),         # the value it compares against
        "value": torch.tensor(tree.tree_.value[:, 0, :], dtype=torch.float64),        # class counts in each node
        "classes": torch.tensor(tree.classes_, dtype=torch.long),                     # [0, 1]
        # What predict.py needs to prepare new rows exactly as in training:
        "feature_names": list(features.transform(X_train.head()).columns),   # column order the tree expects
        "temperature_fill": float(features.temperature_fill_),               # value for missing temperatures
        "temperature_high": float(limits["temperature_high"]),               # for the temp_over_90 flag
        "vibration_high": float(limits["vibration_high"]),                   # for the vibration_over_80 flag
        "alert_threshold": float(threshold),
    }, path)


def main():
    """
    Run the whole pipeline: load, split by time, tune, test once, check overfitting and save everything.

    Returns:
        None. Results are printed and the files are written to decision_tree.output_dir (config.yaml).
    """
    config = load_config("config.yaml")
    cfg = config["decision_tree"]
    threshold = config["evaluation"]["threshold"]
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load
    X, y = load_clean_data(config)

    # 2. Split by time: the test rows come AFTER the training rows, like real future readings
    X_train, X_test, y_train, y_test = time_split(X, y, cfg["test_size"])
    print(f"Train rows: {len(X_train):,}   Test rows: {len(X_test):,}")

    # 3. Tune: FeatureEngineer (fills missing temperature, adds flags) then the tree, in one pipeline.
    #    Putting both in one Pipeline means the fill value is learned from the training rows only.
    model = Pipeline([("features", FeatureEngineer(config)),
                      ("tree", DecisionTreeClassifier(random_state=cfg["random_state"]))])
    # "tree__max_depth" means "the max_depth setting of the step called tree"; GridSearchCV tries every combination
    grid = {f"tree__{name}": values for name, values in cfg["param_grid"].items()}
    folds = TimeSeriesSplit(n_splits=cfg["cv_folds"])   # every fold tests on rows after the ones it trained on
    search = GridSearchCV(model, grid, cv=folds, scoring=tuning_score(cfg["objective"], threshold), n_jobs=-1)
    search.fit(X_train, y_train)          # n_jobs=-1 above: use every CPU core
    model = search.best_estimator_        # the best combination, re-trained on all the training rows
    best_settings = {name.replace("tree__", ""): value for name, value in search.best_params_.items()}
    print(f"Best settings: {best_settings}")

    # 4. Test once on rows the model has never seen
    alert = flagged(model, X_test, threshold)
    # confusion matrix = 2x2 count table; .ravel() flattens it into: correct "no", false alarms, missed, caught
    tn, fp, fn, tp = confusion_matrix(y_test, alert, labels=[0, 1]).ravel()
    test_scores = {
        "recall": round(recall_score(y_test, alert), 4),        # share of real cases caught
        "precision": round(precision_score(y_test, alert), 4),  # share of alerts that were real
        "f1": round(f1_score(y_test, alert), 4),                # balance of the two
        "pr_auc": round(average_precision_score(y_test, model.predict_proba(X_test)[:, 1]), 4),  # quality at every threshold
        "caught": int(tp), "missed": int(fn), "false_alarms": int(fp), "correct_no": int(tn),
    }
    print("Test results:", test_scores)

    # 5. Overfitting check
    fit_check = check_overfitting(model, X_train, y_train, folds, cfg["bias_variance"], threshold)

    # 6. Save: which columns the tree used most, its rules in plain text, and the results
    names = list(model.named_steps["features"].transform(X_test.head()).columns)   # final columns, incl. the flags
    tree = model.named_steps["tree"]
    # feature_importances_ = how much each column reduced the tree's uncertainty (they add up to 1)
    importance = pd.Series(tree.feature_importances_, index=names).sort_values()
    print("\nFeature importance:\n" + importance.sort_values(ascending=False).round(4).to_string())

    fig, ax = plt.subplots(figsize=(7, 4))
    importance.plot.barh(ax=ax, title="Which features matter most?")
    plt.tight_layout()
    fig.savefig(out / "decision_tree_feature_importance.png", dpi=130)

    joblib.dump({"model": model, "threshold": threshold}, out / "decision_tree.joblib")   # reload with joblib.load
    (out / "decision_tree_rules.txt").write_text(export_text(tree, feature_names=names))  # the tree as if/else rules
    results = {"tree_on_failed": cfg["tree_on_failed"], "best_settings": best_settings,
               "test": test_scores, "overfitting_check": fit_check,
               "feature_importance": importance.sort_values(ascending=False).round(4).to_dict()}
    (out / "decision_tree_metrics.json").write_text(json.dumps(results, indent=2))
    # One row per setting combination that was tried, best first
    tuning = pd.DataFrame(search.cv_results_["params"]).rename(columns=lambda c: c.replace("tree__", ""))
    tuning["score"] = search.cv_results_["mean_test_score"].round(4)
    tuning.sort_values("score", ascending=False).to_csv(out / "decision_tree_tuning_results.csv", index=False)
    if cfg["export_pt"]:
        export_pt(model, X_train, config, threshold, out / "decision_tree.pt")
    print(f"\nSaved the model, rules, chart and results to {out}/")


if __name__ == "__main__":
    main()
