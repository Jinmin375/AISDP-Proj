#!/usr/bin/env bash
# Run the whole project: preprocessing, then EDA, then each model one after the other,
# then the prediction on data/predict.csv.
# Usage, from anywhere:  bash run.sh
set -u
cd "$(dirname "$0")"  # always work from the project folder, the one with compose.yaml

# On Windows (WSL or Git Bash) use the Windows Docker, which has the same login setup as PowerShell.
# Without this, bash can fail with "error getting credentials". On Mac and Linux this does nothing.
if command -v docker.exe > /dev/null 2>&1; then
  docker() { docker.exe "$@"; }
fi

failed=()

# Every model needs the cleaned data, so stop here if it cannot be built.
echo "==> preprocessing"
docker compose run --build --rm preprocessing || { echo "Preprocessing failed. Stopping."; exit 1; }

# JupyterLab keeps running, so start it in the background instead of waiting for it.
echo "==> eda (JupyterLab: http://localhost:8888)"
docker compose up --build -d eda || failed+=("eda")

# One failing model should not stop the others; the summary at the end lists what failed.
for model in machine_learning_1 machine_learning_2 machine_learning_3; do
  echo "==> $model"
  docker compose run --build --rm "$model" || failed+=("$model")
done

# The prediction uses the tree that machine_learning_3 saves, so skip it when that model failed.
echo "==> predict (data/predict.csv)"
if [[ " ${failed[*]:-} " == *" machine_learning_3 "* ]]; then
  echo "Skipped: machine_learning_3 failed, so there is no new tree."
else
  docker compose run --build --rm predict || failed+=("predict")
fi

echo
if [ ${#failed[@]} -eq 0 ]; then
  echo "All steps finished."
else
  echo "Failed: ${failed[*]}"
  exit 1
fi