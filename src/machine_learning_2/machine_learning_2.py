"""
Random Forest model: predict maintenance_required (does this machine need maintenance?).

Why a Random Forest: the EDA showed the target follows thresholds (temperature > 90,
vibration > 80). Every tree in the forest learns rules like these, and many trees voting
together are more stable than one tree.

How it works, in one picture: instead of asking one mechanic, we ask 100. Each "mechanic"
(tree) studied a slightly different random sample of the training rows. Each one votes
yes or no, and the share of "yes" votes is the chance that the machine needs maintenance.

Steps (main() at the bottom runs them in order):
  1. Load    - the team's clean data: 5 sensors (+ machine_status if forest_on_failed is true)
  2. Split   - by time: the first 80% of the timeline trains, the LAST 20% tests
  3. Tune    - try 15 random combinations of settings with time-ordered cross-validation
  4. Test    - score the best forest once on the unseen test rows
  5. Check   - train recall vs cross-validation recall (overfitting check)
  6. Save    - model, results, tuning table, importance chart and confusion matrix

Every setting (file paths, test size, the settings to try) is read from config.yaml,
so different values can be tried without changing this file.

Run from the project folder:  python src/machine_learning_2/machine_learning_2.py
"""

import json                # saves the results as a readable .json file
import sys
from pathlib import Path   # builds file paths that work on Windows, Mac and Linux

# preprocessing.py sits one folder up, in src/. Adding src/ to the list of places Python
# looks for code lets us import the team's shared cleaning code further down.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/preprocessing.py

import joblib              # saves the trained model to a file, so it can be reused without retraining
import matplotlib

matplotlib.use("Agg")  # draw charts without a screen (needed inside Docker)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline

# The team's shared code (src/preprocessing.py), so every model cleans the data in the same way
from preprocessing import FeatureEngineer, clean_data, load_config, load_data, split_failed_machines


def load_clean_data(config):
    """
    Return the features X and the target y, in time order.

    X = the columns the forest learns from. y = the answer column, maintenance_required (0 or 1).
    Failed machines (machine_status == 2) are kept or removed, depending on forest_on_failed
    in config.yaml.
    """
    # clean_data (shared code) flips negative vibration to positive, keeps the useful columns and
    # sorts the rows by time. It does NOT fill missing temperatures: that happens later, after the
    # split, so the test rows can never influence it.
    df = clean_data(load_data(config["data"]["raw_path"]), config)
    columns = list(config["data"]["sensor_columns"])   # the 5 sensors, listed in config.yaml
    if config["random_forest"]["forest_on_failed"]:
        columns.append("machine_status")      # lets the forest learn "failed machine -> maintenance"
    else:
        df, _ = split_failed_machines(df, config)   # or: leave the failed machines' rows out
    return df[columns], df[config["data"]["target"]]


def make_scorer(objective, threshold):
    """
    Tuning score: recall (share of real cases caught), minus a penalty when precision
    (share of alerts that were real) falls below objective.min_precision.
    A row is flagged when its predicted probability is at least `threshold`.

    Example with min_precision 0.90 and penalty_weight 5 (the values in config.yaml):
      recall 0.87, precision 0.95  ->  score 0.87                    (no penalty)
      recall 0.95, precision 0.80  ->  score 0.95 - 5 x 0.10 = 0.45  (too many false alarms)
    So the search cannot "win" by flagging every machine.
    """
    # A function inside a function: score() remembers objective and threshold, and has the
    # (model, X, y) shape that RandomizedSearchCV expects from a scoring function.
    def score(model, X, y):
        # predict_proba gives 2 numbers per row: [chance of 0, chance of 1].
        # [:, 1] keeps the chance of 1 (needs maintenance); ">= threshold" turns it into True/False.
        alert = model.predict_proba(X)[:, 1] >= threshold
        recall, precision = recall_score(y, alert), precision_score(y, alert, zero_division=0)
        # max(0, ...) means there is no penalty at all while precision is at or above the minimum
        return recall - objective["penalty_weight"] * max(0.0, objective["min_precision"] - precision)
    return score


def scores(y, alert):
    """
    Recall, precision, F1 and the confusion-matrix counts.

    y = the real answers. alert = the forest's answers (True = needs maintenance).
    """
    # The confusion matrix sorts every row into one of 4 boxes. ravel() flattens the 2x2 table
    # into 4 numbers, and labels=[0, 1] fixes their order:
    #   tn = correct "no"   fp = false alarm   fn = missed   tp = caught
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
    return {"recall": round(recall_score(y, alert), 4), "precision": round(precision_score(y, alert), 4),
            "f1": round(f1_score(y, alert), 4), "caught": int(tp), "missed": int(fn),
            "false_alarms": int(fp), "correct_no": int(tn)}


def check_overfitting(model, X_train, y_train, folds, threshold, limits):
    """
    Compare recall on the training rows with cross-validation recall.

    Like a student: 100% on practice papers they have already seen but much less on new ones
    means they memorised the answers (overfitting). Similar, high scores on both = a good fit.
    The limits (max_gap 0.05, min_recall 0.70) come from bias_variance in config.yaml.
    """
    def recall_at(m, X, y):
        # recall, using the same alert threshold as everywhere else in this file
        return recall_score(y, m.predict_proba(X)[:, 1] >= threshold)

    # Recall on the rows the forest learned from (the practice papers it has seen)
    train_recall = recall_at(model, X_train, y_train)
    # Recall on rows it did NOT learn from: cross_val_score retrains a copy of the forest on each
    # fold's earlier rows, scores it on the later rows, and .mean() averages the folds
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
    # --- Chart 1: feature importance (which columns the trees relied on most) ---
    # named_steps["features"] is the FeatureEngineer step of the pipeline. Running it on just 5 rows
    # (.head()) is a quick way to get the final column names: the inputs plus the 3 added flags.
    names = model.named_steps["features"].transform(X_test.head()).columns   # columns + 3 flags
    # feature_importances_ = how much each column helped the trees split the data (they add up to 1)
    importance = pd.Series(model.named_steps["forest"].feature_importances_, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    importance.plot.barh(ax=ax, title="Which features matter most?")   # horizontal bar chart
    plt.tight_layout()
    fig.savefig(out / "random_forest_feature_importance.png", dpi=130)

    # --- Chart 2: confusion matrix (correct "no", false alarms, missed, caught) ---
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, alert, ax=ax, colorbar=False, values_format=",",
                                            display_labels=["no maintenance", "maintenance"])
    ax.set_title("Random Forest - test rows")
    plt.tight_layout()
    fig.savefig(out / "random_forest_confusion_matrix.png", dpi=130)
    # Also return the importance numbers, so main() can save them in the metrics file
    return importance.sort_values(ascending=False).round(4).to_dict()


def main():
    """Run the six steps in order: load, split, tune, test, check, save."""
    # Read every setting from config.yaml. cfg = only this model's section (random_forest:)
    config = load_config("config.yaml")
    cfg = config["random_forest"]
    threshold = config["evaluation"]["threshold"]   # one decision threshold shared by every model
    out = Path(cfg["output_dir"])                   # where the results go: saved_model/
    out.mkdir(parents=True, exist_ok=True)          # create the folder if it does not exist yet

    # 1-2. Load, then split by time: the test rows come AFTER the training rows, like future readings
    X, y = load_clean_data(config)
    # With test_size 0.2: cut = 80,000, so rows 0 to 79,999 train and rows 80,000 to 99,999 test.
    # No shuffling: the rows are already in time order, so the test rows are the newest ones.
    cut = int(len(X) * (1 - cfg["test_size"]))
    X_train, X_test, y_train, y_test = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    print(f"Columns: {list(X.columns)}   Train rows: {len(X_train):,}   Test rows: {len(X_test):,}")

    # 3. Tune: FeatureEngineer (fills missing temperature, adds flags) then the forest, in one pipeline
    # The Pipeline joins the two steps into one model. Every time it is trained, FeatureEngineer first
    # learns the average temperature from THOSE training rows only, then the forest is trained.
    # So the test rows (and each fold's checking rows) never leak into training.
    # random_state = a fixed seed, so every run builds the same forest.
    # n_jobs=-1 = use every CPU core to build trees at the same time (faster).
    model = Pipeline([("features", FeatureEngineer(config)),
                      ("forest", RandomForestClassifier(random_state=cfg["random_state"], n_jobs=-1))])
    # The settings to try come from param_grid in config.yaml. "forest__" in front of each name
    # tells the Pipeline which step a setting belongs to (the step called "forest").
    grid = {f"forest__{name}": values for name, values in cfg["param_grid"].items()}
    folds = TimeSeriesSplit(n_splits=cfg["cv_folds"])   # each fold tests on rows after the ones it trained on
    # With 3 folds, the 80,000 training rows become 4 blocks of 20,000:
    #   fold 1: train on block 1,     check on block 2
    #   fold 2: train on blocks 1-2,  check on block 3
    #   fold 3: train on blocks 1-3,  check on block 4
    # RandomizedSearchCV tries n_iter (15) random combinations from the grid, scores each one on the
    # folds with make_scorer, keeps the best, then retrains it on all 80,000 training rows.
    # verbose=1 prints its progress while it runs.
    search = RandomizedSearchCV(model, grid, n_iter=cfg["n_iter"], cv=folds, random_state=cfg["random_state"],
                                scoring=make_scorer(cfg["objective"], threshold), verbose=1)
    search.fit(X_train, y_train)            # the slow part: about 4 minutes
    model = search.best_estimator_          # the winning forest, already trained on all training rows
    # Remove the "forest__" in front of each name, so the printed settings are easier to read
    best = {name.replace("forest__", ""): value for name, value in search.best_params_.items()}
    print(f"Best settings: {best}")

    # 4. Test once on rows the model has never seen
    # alert = True for every test row whose chance of maintenance is at least the threshold (0.5)
    alert = model.predict_proba(X_test)[:, 1] >= threshold
    results = {"forest_on_failed": cfg["forest_on_failed"], "best_settings": best, "test": scores(y_test, alert)}
    if cfg["forest_on_failed"]:
        # Failed machines are caught by one simple rule, so also score the idle/running machines only:
        # that is what the sensors really predict.
        # working = True for rows whose machine has NOT failed (status 0 = idle, 1 = running)
        working = (X_test["machine_status"] != config["preprocessing"]["failed_status_value"]).to_numpy()
        results["test_working_machines_only"] = scores(y_test[working], alert[working])
    print("Test results:", json.dumps(results["test"]))

    # 5. Overfitting check: recall on the training rows vs recall in cross-validation
    results["overfitting_check"] = check_overfitting(model, X_train, y_train, folds, threshold,
                                                     cfg["bias_variance"])

    # 6. Save everything to saved_model/
    results["feature_importance"] = save_charts(model, X_test, y_test, alert, out)   # the 2 .png charts
    # The trained pipeline + the threshold, so predictions can be made later without retraining:
    #   saved = joblib.load("saved_model/random_forest.joblib")
    joblib.dump({"model": model, "threshold": threshold}, out / "random_forest.joblib")
    (out / "random_forest_metrics.json").write_text(json.dumps(results, indent=2))   # all the scores
    # A table of every combination tried and its score, best first. Empty settings
    # (None, e.g. "no depth limit") are written as "none" so the CSV is easy to read.
    tuning = pd.DataFrame(search.cv_results_["params"]).rename(columns=lambda c: c.replace("forest__", ""))
    tuning["score"] = search.cv_results_["mean_test_score"].round(4)
    tuning.astype(object).fillna("none").sort_values("score", ascending=False).to_csv(
        out / "random_forest_tuning_results.csv", index=False)
    print(f"Saved the model, results and charts to {out}/")


# Run main() only when this file is run directly (python machine_learning_2.py),
# not when another file imports something from it.
if __name__ == "__main__":
    main()
