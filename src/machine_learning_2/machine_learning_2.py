"""
Random Forest model: predict maintenance_required from the 5 sensor readings.

Why a Random Forest: the EDA showed the target follows thresholds (temperature > 90,
vibration > 80). Every tree in the forest learns rules like these, and because many trees
vote together, the forest is more stable than a single tree.

The steps, in order (each one is a small function below):
  1. load_clean_data - the team's clean_data(): removes machines already in failure, keeps 5 sensors
  2. split           - 80% train / 20% test (the test rows are never used for training or tuning)
  3. build_model     - FeatureEngineer (fill missing temperature + flags) -> Random Forest
  4. tune            - try 15 random combinations of settings with cross-validation, keep the best F1
  5. evaluate        - recall, precision and F1 on the unseen test rows
  6. check_stability - repeat the test on 10 different splits, to show the result is not luck
  7. explain         - which features matter most (two ways), plus a confusion matrix
  8. save            - model (.joblib), results (.json), tuning table and charts

Run from the project folder (the one that contains config.yaml):
    python src/machine_learning_2/machine_learning_2.py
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
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, precision_score, recall_score
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline

from preprocessing import FeatureEngineer, clean_data, load_config, load_data


def load_clean_data(config):
    """Load the raw CSV and clean it with the team's code. Returns the features X and the target y."""
    raw = load_data(config["data"]["raw_path"])
    df = clean_data(raw, config)
    print(f"Rows: {len(raw):,} raw -> {len(df):,} after cleaning "
          f"(already-failed machines removed: {config['preprocessing']['remove_failed_machines']})")
    target = config["data"]["target"]
    return df.drop(columns=target), df[target]


def at_threshold(metric, threshold):
    """A scorer that flags a row when its probability is at least the shared threshold, then applies `metric`."""
    def scorer(model, X, y):
        return metric(y, model.predict_proba(X)[:, 1] >= threshold)
    return scorer


def build_model(config, seed):
    """FeatureEngineer and the forest in one pipeline, so the median is learned from training data only."""
    return Pipeline([
        ("features", FeatureEngineer(config)),
        ("forest", RandomForestClassifier(random_state=seed, n_jobs=-1)),  # n_jobs=-1: use every CPU core
    ])


def tune(model, X_train, y_train, cfg, threshold):
    """Try n_iter random combinations from param_grid with cross-validation, then refit the best one (best F1)."""
    grid = {f"forest__{name}": values for name, values in cfg["param_grid"].items()}
    folds = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["random_state"])
    search = RandomizedSearchCV(model, grid, n_iter=cfg["n_iter"], cv=folds,
                                scoring={"f1": at_threshold(f1_score, threshold), "recall": at_threshold(recall_score, threshold),
                                     "precision": at_threshold(precision_score, threshold)}, refit="f1",
                                random_state=cfg["random_state"], verbose=1)
    search.fit(X_train, y_train)
    best = {k.replace("forest__", ""): v for k, v in search.best_params_.items()}
    print(f"Best settings (cross-validated F1 = {search.best_score_:.4f}): {best}")
    return search


def tuning_table(search):
    """One row per combination that was tried, best first."""
    results = search.cv_results_
    table = pd.DataFrame(results["params"]).rename(columns=lambda c: c.replace("forest__", ""))
    table = table.astype(object).fillna("none")
    table.insert(0, "rank", results["rank_test_f1"])
    for metric in ("recall", "precision", "f1"):
        table[metric] = results[f"mean_test_{metric}"].round(4)
    return table.sort_values("rank", kind="stable").reset_index(drop=True)


def evaluate(model, X_test, y_test, threshold):
    """Score the model on rows it has never seen, flagging a row when probability >= threshold."""
    pred = model.predict_proba(X_test)[:, 1] >= threshold
    return {
        "threshold": threshold,
        "recall": round(recall_score(y_test, pred), 4),        # share of real failures we caught
        "precision": round(precision_score(y_test, pred), 4),  # share of alerts that were real
        "f1": round(f1_score(y_test, pred), 4),                # balance of the two
    }


def check_stability(model, X, y, cfg, threshold):
    """
    Re-test the chosen settings on many different train/test splits.

    One test split can be lucky or unlucky, so we split the data 5 ways, twice, and report the
    average score and how much it moves (mean +/- standard deviation).
    """
    folds = RepeatedStratifiedKFold(n_splits=cfg["stability_folds"], n_repeats=cfg["stability_repeats"],
                                    random_state=cfg["random_state"])
    scores = cross_validate(clone(model), X, y, cv=folds, scoring={"recall": at_threshold(recall_score, threshold),
                                                           "precision": at_threshold(precision_score, threshold),
                                                           "f1": at_threshold(f1_score, threshold)})
    stability = {}
    for metric in ("recall", "precision", "f1"):
        values = scores[f"test_{metric}"]
        stability[metric] = {"mean": round(values.mean(), 4), "std": round(values.std(), 4)}
        print(f"  {metric}: {values.mean():.4f} +/- {values.std():.4f}")
    return stability


def explain(model, X_test, y_test, cfg, out, threshold):
    """
    Which features matter most, measured two ways and saved as charts:
      * forest importance      - built in: how much each feature helped the trees split the data
      * permutation importance - shuffle one column of the test rows and see how much F1 drops
                                 (a big drop means the model really relies on that column)
    """
    forest = model.named_steps["forest"]
    names = list(model.named_steps["features"].transform(X_test.head()).columns)  # 5 sensors + 3 flags
    forest_importance = pd.Series(forest.feature_importances_, index=names).sort_values()

    shuffled = permutation_importance(model, X_test, y_test, scoring=at_threshold(f1_score, threshold),
                                      n_repeats=cfg["importance_repeats"], random_state=cfg["random_state"])
    permutation = pd.Series(shuffled.importances_mean, index=X_test.columns).sort_values()

    print("\nForest importance:\n" + forest_importance.sort_values(ascending=False).round(4).to_string())
    print("\nPermutation importance (drop in F1):\n" + permutation.sort_values(ascending=False).round(4).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    forest_importance.plot.barh(ax=left, title="Forest importance")
    permutation.plot.barh(ax=right, title="Permutation importance (drop in F1)", color="tab:orange")
    plt.tight_layout()
    fig.savefig(out / "random_forest_feature_importance.png", dpi=130)

    # Confusion matrix: how many test rows were predicted right and wrong.
    fig, ax = plt.subplots(figsize=(5, 4))
    flagged = model.predict_proba(X_test)[:, 1] >= threshold
    ConfusionMatrixDisplay.from_predictions(y_test, flagged, ax=ax, colorbar=False, values_format=",",
                                            display_labels=["no maintenance", "maintenance"])
    ax.set_title("Random Forest - test rows")
    plt.tight_layout()
    fig.savefig(out / "random_forest_confusion_matrix.png", dpi=130)

    return {"forest_importance": forest_importance.round(4).to_dict(),
            "permutation_importance": permutation.round(4).to_dict()}


def main():
    config = load_config("config.yaml")
    cfg = config["random_forest"]
    threshold = config["evaluation"]["threshold"]  # the same decision threshold for every model
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    X, y = load_clean_data(config)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], stratify=y, random_state=cfg["random_state"])
    print(f"Train rows: {len(X_train):,}   Test rows: {len(X_test):,}")

    search = tune(build_model(config, cfg["random_state"]), X_train, y_train, cfg, threshold)
    model = search.best_estimator_

    results = {"best_settings": {k.replace("forest__", ""): v for k, v in search.best_params_.items()}}
    results["test"] = evaluate(model, X_test, y_test, threshold)
    print("\nTest results:", results["test"])

    print("\nStability over many splits:")
    results["stability"] = check_stability(model, X, y, cfg, threshold)
    results["importance"] = explain(model, X_test, y_test, cfg, out, threshold)

    joblib.dump({"model": model, "threshold": threshold}, out / "random_forest.joblib")
    tuning_table(search).to_csv(out / "random_forest_tuning_results.csv", index=False, encoding="utf-8-sig")
    (out / "random_forest_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved the model, results and charts to {out}/")


if __name__ == "__main__":
    main()
