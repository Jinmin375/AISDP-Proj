"""
Predict maintenance for raw machine readings with the saved decision tree.

For every reading:
  * a machine that has already failed (machine_status == failed_status_value) always needs
    maintenance, so a rule answers for it, as in training (EDA 6.4)
  * every other reading goes through the decision tree saved by machine_learning_3
    (decision_tree.pt), after the same preparation as in training: vibration made positive
    (EDA 2.3) and the missing temperature filled with the value learned from the training rows

The input is data/predict.csv: raw readings in the same format as data/proj_machine_readings.csv.
It needs the sensor columns and, for the failure rule, machine_status. If it also has
maintenance_required, the predictions are scored. The predictions are saved to
outputs/predictions.csv. Run it from the project folder, after machine_learning_3 has saved
its model:

    python src/prediction/predict.py

Use --input, --output and --model to read or write other files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

# preprocessing.py sits in src/, one folder above this file (in Docker it sits next to it).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing import load_config, load_data  # noqa: E402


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
        sensors (pd.DataFrame): Sensor readings with a positive vibration.

    Returns:
        np.ndarray: One row per reading, as float32.

    """
    X = sensors.copy()
    # The flags are built BEFORE filling, so a missing temperature never counts as "too hot".
    # They are always built, as in FeatureEngineer; feature_names picks the ones the tree uses.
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


def predict_tree(model: dict, sensors: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Predict with the decision tree.

    Args:
        model (dict): The exported tree from load_model.
        sensors (pd.DataFrame): Sensor readings with a positive vibration.

    Returns:
        tuple[np.ndarray, np.ndarray]: The predicted class (0 or 1) and the share of
            training rows in the same leaf that needed maintenance.

    """
    leaves = find_leaves(model, prepare_features(model, sensors))
    values = np.asarray(model["value"])[leaves]
    classes = np.asarray(model["classes"])

    probabilities = values / values.sum(axis=1, keepdims=True)  # counts or shares, both work
    return classes[values.argmax(axis=1)], probabilities[:, list(classes).index(1)]


def predict(readings: pd.DataFrame, model: dict, config: dict) -> pd.DataFrame:
    """
    Predict maintenance for raw readings: the failure rule first, the tree for the rest.

    Args:
        readings (pd.DataFrame): Raw readings with the sensor columns (and machine_status).
        model (dict): The exported tree from load_model.
        config (dict): The loaded config.yaml.

    Returns:
        pd.DataFrame: The input rows, unchanged, plus predicted_maintenance (0/1),
            maintenance_probability and decided_by ("rule" or "tree").

    """
    sensor_columns = config["data"]["sensor_columns"]
    missing = [column for column in sensor_columns if column not in readings.columns]
    if missing:
        raise KeyError(f"The input is missing the sensor columns: {missing}")

    sensors = readings[sensor_columns].copy()
    sensors["vibration"] = sensors["vibration"].abs()  # negative vibration is a sign error

    failed_value = config["preprocessing"]["failed_status_value"]
    if "machine_status" in model["feature_names"]:
        # This tree was trained with machine_status, so it learned the failure rule itself.
        if "machine_status" not in readings.columns:
            raise KeyError("The input needs a machine_status column: the tree was trained with it.")
        sensors["machine_status"] = readings["machine_status"]
        failed = pd.Series(False, index=readings.index)  # no separate rule: every row goes to the tree
    elif "machine_status" in readings.columns:
        failed = readings["machine_status"] == failed_value
    else:
        print("Note: no machine_status column, so every reading goes through the tree.")
        failed = pd.Series(False, index=readings.index)

    result = readings.copy()
    result["predicted_maintenance"] = 1  # the rule for failed machines: always maintenance
    result["maintenance_probability"] = 1.0
    result["decided_by"] = "rule"

    if (~failed).any():
        predicted, probability = predict_tree(model, sensors[~failed])
        result.loc[~failed, "predicted_maintenance"] = predicted
        result.loc[~failed, "maintenance_probability"] = probability
        result.loc[~failed, "decided_by"] = "tree"
    return result


def report(result: pd.DataFrame, target: str) -> None:
    """
    Print how good the predictions are, for all rows and for the tree's rows alone.

    Args:
        result (pd.DataFrame): The output of predict, with the true target column.
        target (str): Name of the true 0/1 column.

    """
    tree_rows = result[result["decided_by"] == "tree"]
    for label, rows in [("all readings", result), ("tree readings only", tree_rows)]:
        truth, predicted = rows[target], rows["predicted_maintenance"]
        tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
        print(f"{label}: recall {recall_score(truth, predicted, zero_division=0):.3f} | "
              f"precision {precision_score(truth, predicted, zero_division=0):.3f} | "
              f"caught {tp}, missed {fn}, false alarms {fp}, correct 'no' {tn}")


def main() -> None:
    """Read the raw readings, predict, save the predictions and print the summary."""
    parser = argparse.ArgumentParser(description="Predict maintenance with the decision tree.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    parser.add_argument("--input", default="data/predict.csv", help="Raw readings CSV.")
    parser.add_argument("--model", help="decision_tree.pt (default: in decision_tree.output_dir).")
    parser.add_argument("--output", default="outputs/predictions.csv", help="Predictions CSV.")
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = args.model or Path(config["decision_tree"]["output_dir"]) / "decision_tree.pt"
    readings = load_data(args.input)

    result = predict(readings, load_model(model_path), config)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Predicted {len(result):,} readings ({result['decided_by'].value_counts().to_dict()}), "
          f"{int(result['predicted_maintenance'].sum()):,} need maintenance. Saved to {output}")

    target = config["data"]["target"]
    if target in result.columns:
        report(result, target)


if __name__ == "__main__":
    main()