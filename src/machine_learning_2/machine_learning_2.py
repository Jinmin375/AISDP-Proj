"""
Random Forest model: predict maintenance_required (does this machine need maintenance?).

Why a Random Forest: the EDA showed the target follows thresholds (temperature > 90,
vibration > 80). Every tree in the forest learns rules like these, and many trees voting
together are more stable than one tree.

Steps (main() at the bottom runs them in order):
  1. Load    - the team's clean data: 5 sensors (+ machine_status if forest_on_failed is true)
  2. Split   - by time: the first 80% of the timeline trains, the LAST 20% tests
  3. Tune    - try 15 random combinations of settings with time-ordered cross-validation
  4. Test    - score the best forest once on the unseen test rows
  5. Check   - train recall vs cross-validation recall (overfitting check)
  6. Save    - model, results, tuning table, importance chart and confusion matrix

Run from the project folder:  python src/machine_learning_2/machine_learning_2.py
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline

from preprocessing import FeatureEngineer, clean_data, load_config, load_data, split_failed_machines


def load_clean_data(config):
    """Return the features X and the target y, in time order (failed machines kept or removed, see config)."""
    df = clean_data(load_data(config["data"]["raw_path"]), config)
    columns = list(config["data"]["sensor_columns"])
    if config["random_forest"]["forest_on_failed"]:
        columns.append("machine_status")      # lets the forest learn "failed machine -> maintenance"
    else:
        df, _ = split_failed_machines(df, config)
    return df[columns], df[config["data"]["target"]]


def make_scorer(objective, threshold):
    """
    Tuning score: recall (share of real cases caught), minus a penalty when precision
    (share of alerts that were real) falls below objective.min_precision.
    A row is flagged when its predicted probability is at least `threshold`.
    """
    def score(model, X, y):
        alert = model.predict_proba(X)[:, 1] >= threshold
        recall, precision = recall_score(y, alert), precision_score(y, alert, zero_division=0)
        return recall - objective["penalty_weight"] * max(0.0, objective["min_precision"] - precision)
    return score


def scores(y, alert):
    """Recall, precision, F1 and the confusion-matrix counts."""
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
    return {"recall": round(recall_score(y, alert), 4), "precision": round(precision_score(y, alert), 4),
            "f1": round(f1_score(y, alert), 4), "caught": int(tp), "missed": int(fn),
            "false_alarms": int(fp), "correct_no": int(tn)}


def check_overfitting(model, X_train, y_train, folds, threshold, limits):
    """Compare recall on the training rows with cross-validation recall."""
    def recall_at(m, X, y):
        return recall_score(y, m.predict_proba(X)[:, 1] >= threshold)

    train_recall = recall_at(model, X_train, y_train)
    cv_recall = cross_val_score(model, X_train, y_train, cv=folds, scoring=recall_at).mean()
    if train_recall - cv_recall > limits["max_gap"]:
        verdict = "overfitting"     # much better on rows it has seen than on new rows
    elif train_recall < limits["min_recall"]:
        verdict = "underfitting"    # weak even on the rows it learned from
    else:
        verdict = "good fit"
    print(f"Recall: train {train_recall:.3f} | cross-validation {cv_recall:.3f} -> {verdict}")
    return {"train_recall": round(train_recall, 4), "cv_recall": round(cv_recall, 4), "verdict": verdict}


def save_charts(model, X_test, y_test, alert, out):
    """Save the forest's feature importance and the confusion matrix of the test rows."""
    names = model.named_steps["features"].transform(X_test.head()).columns   # columns + 3 flags
    importance = pd.Series(model.named_steps["forest"].feature_importances_, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    importance.plot.barh(ax=ax, title="Which features matter most?")
    plt.tight_layout()
    fig.savefig(out / "random_forest_feature_importance.png", dpi=130)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, alert, ax=ax, colorbar=False, values_format=",",
                                            display_labels=["no maintenance", "maintenance"])
    ax.set_title("Random Forest - test rows")
    plt.tight_layout()
    fig.savefig(out / "random_forest_confusion_matrix.png", dpi=130)
    return importance.sort_values(ascending=False).round(4).to_dict()


def main():
    config = load_config("config.yaml")
    cfg = config["random_forest"]
    threshold = config["evaluation"]["threshold"]   # one decision threshold shared by every model
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    # 1-2. Load, then split by time: the test rows come AFTER the training rows, like future readings
    X, y = load_clean_data(config)
    cut = int(len(X) * (1 - cfg["test_size"]))
    X_train, X_test, y_train, y_test = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    print(f"Columns: {list(X.columns)}   Train rows: {len(X_train):,}   Test rows: {len(X_test):,}")

    # 3. Tune: FeatureEngineer (fills missing temperature, adds flags) then the forest, in one pipeline
    model = Pipeline([("features", FeatureEngineer(config)),
                      ("forest", RandomForestClassifier(random_state=cfg["random_state"], n_jobs=-1))])
    grid = {f"forest__{name}": values for name, values in cfg["param_grid"].items()}
    folds = TimeSeriesSplit(n_splits=cfg["cv_folds"])   # each fold tests on rows after the ones it trained on
    search = RandomizedSearchCV(model, grid, n_iter=cfg["n_iter"], cv=folds, random_state=cfg["random_state"],
                                scoring=make_scorer(cfg["objective"], threshold), verbose=1)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    best = {name.replace("forest__", ""): value for name, value in search.best_params_.items()}
    print(f"Best settings: {best}")

    # 4. Test once on rows the model has never seen
    alert = model.predict_proba(X_test)[:, 1] >= threshold
    results = {"forest_on_failed": cfg["forest_on_failed"], "best_settings": best, "test": scores(y_test, alert)}
    if cfg["forest_on_failed"]:
        # Failed machines are caught by one simple rule, so also score the idle/running machines only:
        # that is what the sensors really predict.
        working = (X_test["machine_status"] != config["preprocessing"]["failed_status_value"]).to_numpy()
        results["test_working_machines_only"] = scores(y_test[working], alert[working])
    print("Test results:", json.dumps(results["test"]))

    # 5. Overfitting check
    results["overfitting_check"] = check_overfitting(model, X_train, y_train, folds, threshold,
                                                     cfg["bias_variance"])

    # 6. Save
    results["feature_importance"] = save_charts(model, X_test, y_test, alert, out)
    joblib.dump({"model": model, "threshold": threshold}, out / "random_forest.joblib")
    (out / "random_forest_metrics.json").write_text(json.dumps(results, indent=2))
    tuning = pd.DataFrame(search.cv_results_["params"]).rename(columns=lambda c: c.replace("forest__", ""))
    tuning["score"] = search.cv_results_["mean_test_score"].round(4)
    tuning.astype(object).fillna("none").sort_values("score", ascending=False).to_csv(
        out / "random_forest_tuning_results.csv", index=False)
    print(f"Saved the model, results and charts to {out}/")


if __name__ == "__main__":
    main()
