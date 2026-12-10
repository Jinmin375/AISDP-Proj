FROM python:3.11-slim
WORKDIR /app
COPY requirements1.txt .
RUN pip install --no-cache-dir -r requirements1.txt
COPY src/machine_learning_1/machine_learning_1.py .
COPY src/preprocessing.py .
COPY config.yaml .
CMD ["python", "machine_learning_1.py"]