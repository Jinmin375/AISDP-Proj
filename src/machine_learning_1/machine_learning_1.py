"""Predictive maintenance classifier - one model: gradient boosting.

Predicts `maintenance_required` (0 / 1) from machine sensor readings.

Pipeline
  1. Load the cleaned CSV and (optionally) drop machines that have already failed.
  2. Stratified train / test split.
  3. Permutation feature importance, then drop the weak sensors (one switch in the config).
  4. Optuna tunes a HistGradientBoostingClassifier (hyper-parameters + decision threshold)
     to maximise recall while keeping precision above a floor.
  5. The tuned model is scored once on the untouched test set; metrics, charts and the model are saved.

Progress is printed as it runs: numbered stages, one line per Optuna trial (with an ETA) and a
"still working" heartbeat, so `docker compose up` never looks frozen.

Every setting comes from the config file - nothing is hard-coded here.

Run:  python machine_learning_1.py [--config path/to/config1.yaml]
"""
import argparse
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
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

log = logging.getLogger("maintenance")


class ConfigError(Exception):
    """A problem with the config file (shown as a one-line error instead of a traceback)."""


REQUIRED_SECTIONS = ["paths", "data", "split", "feature_selection", "feature_importance", "model",
                     "optuna", "progress", "output"]


# ----------------------------------------------------------------------------- progress
def fmt_time(seconds):
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


class Progress:
    """Numbered stages plus a heartbeat thread that prints a 'still working' line every N seconds."""

    def __init__(self):
        self.t0 = time.time()
        self.total = 0
        self.n = 0
        self.stage_name = "starting"
        self.detail_text = ""
        self._stop = threading.Event()

    def start(self, total_stages, heartbeat_seconds):
        self.total, self.t0 = total_stages, time.time()
        if heartbeat_seconds and heartbeat_seconds > 0:
            threading.Thread(target=self._beat, args=(heartbeat_seconds,), daemon=True).start()

    def stage(self, name):
        self.n += 1
        self.stage_name, self.detail_text = name, ""
        log.info("[%d/%d] %s | elapsed %s", self.n, self.total, name, fmt_time(self.elapsed()))

    def note(self, text):
        """A sub-step inside the current stage: logged now and shown by the heartbeat."""
        self.detail_text = text
        log.info("      %s", text)

    def detail(self, text):
        """Update what the heartbeat reports, without printing a line."""
        self.detail_text = text

    def elapsed(self):
        return time.time() - self.t0

    def _beat(self, every):
        while not self._stop.wait(every):
            extra = f" - {self.detail_text}" if self.detail_text else ""
            log.info("      ... still working: %s%s | elapsed %s", self.stage_name, extra, fmt_time(self.elapsed()))

    def stop(self):
        self._stop.set()


PROGRESS = Progress()


def setup_logging():
    """Log to stdout and flush after every line, so `docker compose up` shows progress live."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, force=True,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


# ----------------------------------------------------------------------------- config
def load_config():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=os.environ.get("CONFIG_PATH", str(Path(__file__).with_name("config1.yaml"))),
                        help="path to the config file (default: config1.yaml next to this script, or $CONFIG_PATH)")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError(f"{args.config} is missing the section(s) {missing}. Copy them from the latest config1.yaml.")
    log.info("Loaded config from %s", args.config)
    return cfg


# ----------------------------------------------------------------------------- data
def load_data(cfg):
    d = cfg["data"]
    df = pd.read_csv(cfg["paths"]["data_path"])
    needed = list(d["features"]) + [d["target"]]
    if d["filter_failed_machines"]:
        needed.append(d["status_column"])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Columns {missing} are not in {cfg['paths']['data_path']} (found: {list(df.columns)})")

    n0 = len(df)
    if d["drop_duplicates"]:
        df = df.drop_duplicates()
    for col in d.get("abs_columns") or []:
        df[col] = df[col].abs()
    if d["filter_failed_machines"]:
        df = df[df[d["status_column"]] != d["failed_status_value"]]
        log.info("Removed machines already failed (%s == %s)", d["status_column"], d["failed_status_value"])
    df = df.reset_index(drop=True)
    log.info("Rows: %d loaded -> %d used | positive rate %.3f", n0, len(df), df[d["target"]].mean())
    return df[list(d["features"])], df[d["target"]].astype(int)


# ----------------------------------------------------------------------------- metrics
def precision_recall_at(y, proba, threshold):
    """Fast precision / recall in plain numpy - used inside Optuna trials."""
    truth = np.asarray(y) == 1
    pred = np.asarray(proba) >= threshold
    tp = np.count_nonzero(pred & truth)
    n_pred, n_true = np.count_nonzero(pred), np.count_nonzero(truth)
    return (tp / n_pred if n_pred else 0.0, tp / n_true if n_true else 0.0)


def objective_score(precision, recall, obj_cfg):
    """Recall, minus a penalty when precision falls below the allowed floor."""
    shortfall = max(0.0, obj_cfg["min_precision"] - precision)
    return recall - obj_cfg["penalty_weight"] * shortfall


def evaluate(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


# ----------------------------------------------------------------------------- feature selection
def select_features(X_train, y_train, cfg):
    """Rank every candidate column, then apply the switch (and optional automatic filter) from the config."""
    fs, fi = cfg["feature_selection"], cfg["feature_importance"]
    candidates = list(X_train.columns)
    seed = cfg["split"]["random_state"]

    # 1) importance of EVERY candidate column - this is the evidence behind the switch
    if fi["enabled"]:
        PROGRESS.note(f"measuring permutation importance of {len(candidates)} columns ({fi['n_repeats']} shuffles each)")
        X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=fi["validation_size"],
                                                      stratify=y_train, random_state=seed)
        model = HistGradientBoostingClassifier(**cfg["model"]["hist_gradient_boosting"]).fit(X_fit, y_fit)
        res = permutation_importance(model, X_val, y_val, scoring=fi["scoring"], n_repeats=fi["n_repeats"],
                                     random_state=seed, n_jobs=1)
        table = (pd.DataFrame({"feature": candidates, "importance_mean": res.importances_mean,
                               "importance_std": res.importances_std})
                 .sort_values("importance_mean", ascending=False).reset_index(drop=True))
        log.info("Permutation importance (%s):\n%s", fi["scoring"], table.round(4).to_string(index=False))
    else:
        table = pd.DataFrame({"feature": candidates, "importance_mean": np.nan, "importance_std": np.nan})

    # 2) the manual switch: drop the weak sensors by name
    keep = list(candidates)
    status = {c: "used" for c in candidates}
    if fs["drop_low_impact_sensors"]:
        unknown = [c for c in fs["low_impact_sensors"] if c not in candidates]
        if unknown:
            log.warning("feature_selection.low_impact_sensors lists columns that are not in data.features: %s", unknown)
        for col in fs["low_impact_sensors"]:
            if col in keep:
                keep.remove(col)
                status[col] = "dropped (drop_low_impact_sensors switch)"
        log.info("Switch drop_low_impact_sensors = true -> dropped %s", [c for c in fs["low_impact_sensors"] if c in candidates])
    else:
        log.info("Switch drop_low_impact_sensors = false -> keeping every column in data.features")

    # 3) optional automatic filter by importance
    if fi["enabled"] and fi["apply_filter"]:
        strong = table.loc[table.importance_mean > fi["min_importance"], "feature"].tolist()
        filtered = [c for c in keep if c in strong]
        if len(filtered) < fi["min_features"]:
            filtered = [f for f in table["feature"] if f in keep][: fi["min_features"]]
        for col in keep:
            if col not in filtered:
                status[col] = "dropped (importance filter)"
        keep = [c for c in candidates if c in filtered]

    if not keep:
        raise ConfigError("No features left to train on - check feature_selection in the config.")
    table["selected"] = table["feature"].isin(keep)
    table["status"] = table["feature"].map(status)
    log.info("Training on %d feature(s): %s", len(keep), keep)
    return keep, table


def plot_importance(table, path, dpi):
    t = table.dropna(subset=["importance_mean"]).sort_values("importance_mean")
    if t.empty:
        return
    colors = ["#2a78d6" if s else "#b5b3ad" for s in t["selected"]]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(t) + 1.5))
    ax.barh(t["feature"], t["importance_mean"], xerr=t["importance_std"], color=colors, capsize=3)
    ax.set_xlabel("Permutation importance (drop in score when the column is shuffled)")
    ax.set_title("Feature importance (blue = used for training, grey = dropped)", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ----------------------------------------------------------------------------- optuna
def suggest(trial, name, spec):
    """Read one search-space entry from the config: a list = categorical, {low, high[, log]} = number."""
    if isinstance(spec, list):
        return trial.suggest_categorical(name, spec)
    low, high, use_log = spec["low"], spec["high"], spec.get("log", False)
    if isinstance(low, int) and isinstance(high, int) and not use_log:
        return trial.suggest_int(name, low, high)
    return trial.suggest_float(name, float(low), float(high), log=use_log)


def tune_boosting(X_train, y_train, cfg):
    oc = cfg["optuna"]
    total = oc["n_trials"]
    every = max(1, int(cfg["progress"]["log_every_n_trials"]))
    fixed = cfg["model"]["hist_gradient_boosting"]
    skf = StratifiedKFold(oc["cv_folds"], shuffle=True, random_state=oc["seed"])
    optuna.logging.set_verbosity(getattr(optuna.logging, oc["log_level"]))
    t0 = time.time()

    def objective(trial):
        PROGRESS.detail(f"trial {trial.number + 1}/{total} running")
        params = {name: suggest(trial, name, spec) for name, spec in oc["search_space"].items()}
        threshold = suggest(trial, "threshold", oc["threshold"])
        model = HistGradientBoostingClassifier(**fixed, **params)
        proba = cross_val_predict(model, X_train, y_train, cv=skf, method="predict_proba", n_jobs=oc["n_jobs"])[:, 1]
        precision, recall = precision_recall_at(y_train, proba, threshold)
        trial.set_user_attr("cv_precision", float(precision))
        trial.set_user_attr("cv_recall", float(recall))
        return objective_score(precision, recall, oc["objective"])

    def on_trial_done(study, trial):
        """Progress line after each trial: its score, the best so far, elapsed time and ETA."""
        done = trial.number + 1
        if trial.value is None:
            return
        best = study.best_trial
        PROGRESS.detail(f"trial {done}/{total} finished, best score so far {best.value:.4f}")
        if done % every and done != total:
            return
        elapsed = time.time() - t0
        eta = elapsed / done * max(total - done, 0)
        log.info("      Optuna trial %d/%d | score %.4f (precision %.3f, recall %.3f) | best %.4f (trial %d) | "
                 "tuning time %s | ~%s left", done, total, trial.value, trial.user_attrs.get("cv_precision", float("nan")),
                 trial.user_attrs.get("cv_recall", float("nan")), best.value, best.number + 1,
                 fmt_time(elapsed), fmt_time(eta))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=oc["seed"]))
    study.optimize(objective, n_trials=total, timeout=oc["timeout_seconds"], callbacks=[on_trial_done])

    best = dict(study.best_params)
    threshold = best.pop("threshold")
    log.info("Optuna finished | best score %.4f | CV precision %.3f recall %.3f | threshold %.3f",
             study.best_value, study.best_trial.user_attrs["cv_precision"],
             study.best_trial.user_attrs["cv_recall"], threshold)
    return best, threshold, study


# ----------------------------------------------------------------------------- main
def run(cfg):
    out = Path(cfg["paths"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    PROGRESS.stage("Loading data and splitting train / test")
    X, y = load_data(cfg)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["split"]["test_size"], stratify=y, random_state=cfg["split"]["random_state"])
    log.info("Train %d rows | test %d rows", len(X_train), len(X_test))

    # feature importance -> choose the features the model will use
    PROGRESS.stage("Feature importance and feature selection")
    selected, importance = select_features(X_train, y_train, cfg)
    importance.to_csv(out / "feature_importance.csv", index=False)
    plot_importance(importance, out / "feature_importance.png", cfg["output"]["figure_dpi"])

    # tune gradient boosting on the selected features
    oc = cfg["optuna"]
    PROGRESS.stage(f"Tuning gradient boosting with Optuna ({oc['n_trials']} trials x {oc['cv_folds']}-fold CV)")
    best_params, threshold, study = tune_boosting(X_train[selected], y_train, cfg)
    study.trials_dataframe().to_csv(out / "optuna_trials.csv", index=False)

    PROGRESS.stage("Training the final model on all training rows")
    model = HistGradientBoostingClassifier(**cfg["model"]["hist_gradient_boosting"], **best_params)
    model.fit(X_train[selected], y_train)

    # final score on the untouched test set
    PROGRESS.stage("Scoring on the test set and saving results")
    result = evaluate(y_test, model.predict_proba(X_test[selected])[:, 1], threshold)
    metrics = {
        "model": "HistGradientBoostingClassifier",
        "rows_used": int(len(X)),
        "positive_rate": round(float(y.mean()), 4),
        "filter_failed_machines": cfg["data"]["filter_failed_machines"],
        "drop_low_impact_sensors": cfg["feature_selection"]["drop_low_impact_sensors"],
        "selected_features": selected,
        "dropped_features": [c for c in X.columns if c not in selected],
        "best_params": best_params,
        "test_metrics": result,
        "runtime_seconds": round(PROGRESS.elapsed(), 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "best_params.json").write_text(json.dumps({**best_params, "threshold": threshold}, indent=2))
    if cfg["output"]["save_models"]:
        joblib.dump({"model": model, "features": selected, "threshold": threshold},
                    out / "model_hist_gradient_boosting.joblib")

    print("\n=== TEST SET RESULTS (gradient boosting) ===")
    print(pd.DataFrame([result], index=["hist_gradient_boosting"])
          [["threshold", "precision", "recall", "f1", "pr_auc", "roc_auc", "tp", "fp", "fn", "tn"]].to_string())
    print(f"\nCaught {result['tp']} of {result['tp'] + result['fn']} maintenance cases "
          f"({result['fn']} missed) with {result['fp']} false alarms.")
    print(f"Features used: {selected}")
    print(f"Finished in {fmt_time(PROGRESS.elapsed())}. Outputs written to: {out.resolve()}")


def main():
    setup_logging()
    cfg = load_config()
    PROGRESS.start(total_stages=5, heartbeat_seconds=cfg["progress"]["heartbeat_seconds"])
    try:
        run(cfg)
    finally:
        PROGRESS.stop()


if __name__ == "__main__":
    try:
        main()
    except (ConfigError, KeyError, FileNotFoundError) as exc:
        log.error("%s", exc)
        sys.exit(1)