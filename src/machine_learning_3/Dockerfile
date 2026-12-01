FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1

# Install packages first so Docker can cache this layer
COPY requirements3.txt .
RUN pip install --no-cache-dir -r requirements3.txt

# Pipeline code, settings and data
COPY src/ ./src/
COPY config.yaml ./
COPY data/ ./data/

CMD ["python", "src/machine_learning_3/machine_learning_3.py"]