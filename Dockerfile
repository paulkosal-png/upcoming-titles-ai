# Runs the ML pipeline (features -> train) in a container.
#   docker build -t upcoming-titles-ai .
#   docker run --rm upcoming-titles-ai                                   # committed sample
#   docker run --rm -v "$PWD/data:/app/data" -e INPUT_DIR=data/raw upcoming-titles-ai   # your exports
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db \
    INPUT_DIR=data/sample

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY data/sample/ data/sample/
COPY params.yaml .

# Don't run as root inside the container.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

CMD ["sh", "-c", "python -m src.features.build_features --input-dir $INPUT_DIR && python -m src.models.train"]
