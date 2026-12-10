"""
Data loading, cleaning and feature engineering for the predictive-maintenance pipeline.

Every step here comes from a finding in eda.ipynb:
  * vibration values below zero are a sign error  -> take the absolute value   (EDA 2.3)
  * temperature is missing completely at random    -> fill with the mean       (EDA 2.2)
  * temperature and vibration act as thresholds,
    not straight lines                             -> add yes/no flag features (EDA 5, 9)
  * some derived columns leak the target           -> leave them out           (EDA 6)
  * machines already in failure look normal to
    every sensor                                   -> keep machine_status, so a rule
                                                      (status == 2) can answer for them (EDA 6.4)

The cleaned CSV keeps EVERY row and holds only these columns:
    timestamp, machine_id, the 5 sensors, machine_status, maintenance_required (target)

Model 1 trains on this whole table (time series, machine ids and failed machines included).
Models 2 and 3 use the 5 sensors only; sensor_table() gives them that view.

Typical use inside the pipeline:

    config = load_config("config.yaml")
    df = load_data(config["data"]["raw_path"])
    df = clean_data(df, config)             # all rows; time, machine, 5 sensors (no gaps), machine_status, target
    df = sensor_table(df, config)           # models 2 and 3: failed rows out, 5 sensors + target

    target = config["data"]["target"]
    X, y = df.drop(columns=target), df[target]
    # ... train/test split ...
    prep = FeatureEngineer(config)          # optional: adds the yes/no flag columns
    X_train = prep.fit_transform(X_train)
    X_test  = prep.transform(X_test)

Run this file directly to write the cleaned CSV:

    python src/preprocessing.py --config config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin


def load_config(path: str | Path) -> dict:
    """Read the YAML configuration file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the raw sensor readings CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path.resolve()}")
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Fix data errors and keep only the columns the models need. No row is removed.

    Missing temperatures are filled with the mean (or median) of all rows, as set by
    preprocessing.impute_strategy. That value is calculated on the whole dataset, before any
    train/test split, so the test rows have a tiny influence on it.

    Args:
        df (pd.DataFrame): The raw readings, with every column.
        config (dict): The loaded config.yaml.

    Returns:
        pd.DataFrame: In time order: timestamp, machine_id, the sensor columns, machine_status
            (2 = machine already in failure) and the target.

    """
    df = df.copy()

    # Negative vibration is a sign error, not a real reading (EDA 2.3).
    df["vibration"] = df["vibration"].abs()

    # The missing temperatures are random (EDA 2.2), so one typical value is a fair fill.
    strategy = config["preprocessing"]["impute_strategy"]
    if strategy not in ("mean", "median"):
        raise ValueError(f"Unknown impute_strategy: {strategy!r} (use 'mean' or 'median')")
    df["temperature"] = df["temperature"].fillna(df["temperature"].agg(strategy))

    # Keep the time, the machine, the sensors, the status and the target. Every other column
    # leaks the target or carries no signal (EDA 6.5, 7), so it is dropped.
    keep = (["timestamp", "machine_id"] + config["data"]["sensor_columns"]
            + ["machine_status", config["data"]["target"]])
    return df.sort_values(["timestamp", "machine_id"])[keep].reset_index(drop=True)


def split_failed_machines(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate machines that have already failed (machine_status == 2) from the rest.

    Args:
        df (pd.DataFrame): The output of clean_data.
        config (dict): The loaded config.yaml.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (model_df, failed_df):
          * model_df  - idle/running machines; the ML model predicts these.
          * failed_df - machines already in failure; they always need maintenance, so a simple
                        rule handles them instead of the model.

    """
    is_failed = df["machine_status"] == config["preprocessing"]["failed_status_value"]
    return df.loc[~is_failed].reset_index(drop=True), df.loc[is_failed].reset_index(drop=True)


def sensor_table(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    The view used by models 2 and 3: the 5 sensors and the target, without failed machines.

    Args:
        df (pd.DataFrame): The output of clean_data.
        config (dict): The loaded config.yaml.

    Returns:
        pd.DataFrame: The sensor columns plus the target. Rows of machines already in failure are
            removed when preprocessing.remove_failed_machines is true.

    """
    if config["preprocessing"]["remove_failed_machines"]:
        df, _ = split_failed_machines(df, config)
    return df[config["data"]["sensor_columns"] + [config["data"]["target"]]].reset_index(drop=True)


def predict_failed_rule(failed_df: pd.DataFrame) -> pd.Series:
    """Rule for already-failed machines: maintenance is always required."""
    return pd.Series(1, index=failed_df.index, name="maintenance_required")


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Fill missing temperature and add threshold flag features.

    Works like any scikit-learn transformer, so it can sit inside a Pipeline:
      * fit()       learns the fill value for temperature from the TRAINING data only
      * transform() applies that value and builds the flag columns
    """

    def __init__(self, config: dict):
        self.config = config

    def fit(self, X: pd.DataFrame, y=None):
        strategy = self.config["preprocessing"]["impute_strategy"]
        if strategy == "median":
            self.temperature_fill_ = X["temperature"].median()
        elif strategy == "mean":
            self.temperature_fill_ = X["temperature"].mean()
        else:
            raise ValueError(f"Unknown impute_strategy: {strategy!r} (use 'median' or 'mean')")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "temperature_fill_"):
            raise RuntimeError("FeatureEngineer must be fitted before transform().")

        t = self.config["preprocessing"]["thresholds"]
        X = X.copy()

        # Flags are built BEFORE filling, so a missing temperature never counts as "too hot".
        X["temp_missing"] = X["temperature"].isna().astype(int)
        X["temp_over_90"] = (X["temperature"] > t["temperature_high"]).astype(int)
        X["vibration_over_80"] = (X["vibration"] > t["vibration_high"]).astype(int)

        X["temperature"] = X["temperature"].fillna(self.temperature_fill_)
        return X


def main() -> None:
    """Clean the raw CSV (every row kept) and save it."""
    parser = argparse.ArgumentParser(description="Clean the raw machine readings CSV.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    args = parser.parse_args()

    config = load_config(args.config)
    raw = load_data(config["data"]["raw_path"])
    clean = clean_data(raw, config)

    out_path = Path(config["data"]["clean_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out_path, index=False)
    print(f"Saved {len(clean):,} rows x {clean.shape[1]} columns to {out_path}: {list(clean.columns)}")


if __name__ == "__main__":
    main()