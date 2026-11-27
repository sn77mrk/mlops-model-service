# Serving image: the exported champion (release/) is mounted or copied in; the container does not need MLflow server access.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY credit_mlops ./credit_mlops
COPY release ./release
ENV MODEL_PATH=/app/release/model PREDICTION_LOG=/logs/predictions.jsonl
RUN useradd -m app && mkdir -p /logs && chown app /logs
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready').status==200 else 1)"
CMD ["uvicorn", "credit_mlops.serve.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
