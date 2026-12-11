"""
Predict whether machines need maintenance, using the decision tree saved by machine_learning_3.

The input is data/predict.csv: new readings with a timestamp, a machine_id and the five sensor
columns, like the original data file but without any answer columns. For every reading this script
prepares the sensors exactly as in training (vibration made positive, missing temperature filled with
the value learned from the training rows), walks the saved tree (decision_tree.pt) and adds
the column maintenance_required: 1 if the machine needs maintenance, 0 if not.

The result is saved to predictions/predictions.csv. Run it from the project folder, after
machine_learning_3 has saved its model:

    python src/prediction/predict.py

If the tree was trained with machine_status, the input should have that column too (0 idle, 1 running,
2 failed). When it is missing, every machine is treated as running (not failed) and a warning is printed.

Use --input, --output and --model to read or write other files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# preprocessing.py sits in src/, one folder above this file (in Docker it sits next to it).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing import load_config, load_data  # noqa: E402

STATUS_COLUMN = "machine_status"
DEFAULT_STATUS = 1  # "running": used when the input has no machine_status column


def load_model(path: str | Path) -> dict:
    """
    Read the decision tree that machine_learning_3 exported as a PyTorch file.

    Args:
        path (str | Path): Location of decision_tree.pt.

    Returns:
        dict: The tree arrays and what is needed to prepare new data (see export_pt in ML3).

    """
    try:
        import torch  # only needed to read the .pt file

        return torch.load(path, weights_only=True)
    except ImportError as e:
        raise ImportError("PyTorch is needed to read the .pt file: pip install torch") from e
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Model file '{path}' not found. Train it first with machine_learning_3."
        ) from e


def prepare_features(model: dict, sensors: pd.DataFrame) -> np.ndarray:
    """
    Build the columns the tree was trained on, in the same order.

    Args:
        model (dict): The exported tree from load_model.
        sensors (pd.DataFrame): Sensor readings with a positive vibration (and machine_status, if the
            tree uses it).

    Returns:
        np.ndarray: One row per reading, as float32.

    """
    X = sensors.copy()
    # The flags are built BEFORE filling, so a missing temperature never counts as "too hot".
    X["temp_missing"] = X["temperature"].isna().astype(int)
    X["temp_over_90"] = (X["temperature"] > model["temperature_high"]).astype(int)
    X["vibration_over_80"] = (X["vibration"] > model["vibration_high"]).astype(int)

    # The fill value comes from the training rows, never from the new data.
    X["temperature"] = X["temperature"].fillna(model["temperature_fill"])

    # scikit-learn compares float32 values with the stored thresholds, so do the same here.
    return X[model["feature_names"]].to_numpy(dtype=np.float32)


def find_leaves(model: dict, data: np.ndarray) -> np.ndarray:
    """
    Walk every row down the tree until it reaches a leaf.

    Args:
        model (dict): The exported tree from load_model.
        data (np.ndarray): The prepared features from prepare_features.

    Returns:
        np.ndarray: The leaf (node number) that each row ends in.

    """
    left, right = np.asarray(model["children_left"]), np.asarray(model["children_right"])
    feature, threshold = np.asarray(model["feature"]), np.asarray(model["threshold"])

    node = np.zeros(len(data), dtype=np.int64)  # every row starts at the root
    while True:
        active = left[node] != -1  # rows that are not in a leaf yet (a leaf has no children)
        if not active.any():
            return node
        go_left = data[active, feature[node[active]]] <= threshold[node[active]]
        node[active] = np.where(go_left, left[node[active]], right[node[active]])


def predict(readings: pd.DataFrame, model: dict, config: dict) -> pd.DataFrame:
    """
    Add the maintenance prediction to every reading.

    Args:
        readings (pd.DataFrame): New readings with the sensor columns.
        model (dict): The exported tree from load_model.
        config (dict): The loaded config.yaml.

    Returns:
        pd.DataFrame: The input rows, unchanged, plus the target column (1 = needs maintenance).

    """
    sensors = readings[config["data"]["sensor_columns"]].copy()
    sensors["vibration"] = sensors["vibration"].abs()  # negative vibration is a sign error

    if STATUS_COLUMN in model["feature_names"]:
        if STATUS_COLUMN in readings.columns:
            sensors[STATUS_COLUMN] = readings[STATUS_COLUMN].fillna(DEFAULT_STATUS)
        else:
            print(f"WARNING: the model uses {STATUS_COLUMN} but the input has none. "
                  "Assuming no machine has failed, so failed machines will be missed.")
            sensors[STATUS_COLUMN] = DEFAULT_STATUS

    leaves = find_leaves(model, prepare_features(model, sensors))
    values = np.asarray(model["value"])[leaves]  # class counts (or shares) in each row's leaf
    probability = values[:, 1] / values.sum(axis=1)  # classes are [0, 1]

    result = readings.copy()
    result[config["data"]["target"]] = (probability >= model["alert_threshold"]).astype(int)
    return result


def main() -> None:
    """Read the new readings, predict, save the predictions and print the summary."""
    parser = argparse.ArgumentParser(description="Predict maintenance with the decision tree.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    parser.add_argument("--input", default="data/predict.csv", help="New readings CSV.")
    parser.add_argument("--model", help="decision_tree.pt (default: in decision_tree.output_dir).")
    parser.add_argument("--output", default="predictions/predictions.csv", help="Predictions CSV.")
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = args.model or Path(config["decision_tree"]["output_dir"]) / "decision_tree.pt"
    readings = load_data(args.input)

    result = predict(readings, load_model(model_path), config)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Predicted {len(result):,} readings. Saved to {output}")


if __name__ == "__main__":
    main()