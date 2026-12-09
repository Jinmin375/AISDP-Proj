FROM python:3.11-slim
WORKDIR /app
# torch is only needed to read decision_tree.pt; the extra index gives the small CPU-only build
RUN pip install --no-cache-dir pandas numpy pyyaml scikit-learn torch \
    --extra-index-url https://download.pytorch.org/whl/cpu
COPY src/prediction/predict.py src/preprocessing.py ./
COPY config.yaml .
CMD ["python", "predict.py"]