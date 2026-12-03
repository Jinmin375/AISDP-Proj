FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir pandas numpy pyyaml scikit-learn
COPY src/preprocessing.py .
COPY config.yaml .
CMD ["python", "preprocessing.py"]
