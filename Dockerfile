# Fraud-scoring API image. The model is baked in, so every image tag is one
# immutable, reproducible (code + model) release; rollback = run the previous tag.
# The same image runs in Docker/compose and on AWS Lambda: the AWS Lambda Web
# Adapter extension translates Lambda invocations into plain HTTP on port 8000
# and stays inactive outside Lambda.
FROM public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0 AS lambda-adapter
FROM python:3.12-slim
COPY --from=lambda-adapter /lambda-adapter /opt/extensions/lambda-adapter

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true \
    FRAUD_ROOT=/app FRAUD_MODEL_DIR=/app/state/champion FRAUD_PRED_LOG=/data/predictions.db \
    PYTHONPATH=/app/src \
    WEB_CONCURRENCY=2 AWS_LWA_PORT=8000 AWS_LWA_READINESS_CHECK_PATH=/health

WORKDIR /app
COPY requirements-serve.txt .
# optional build secret "pipcert": a CA bundle for builds behind a TLS-inspecting proxy
RUN --mount=type=secret,id=pipcert,required=false \
    if [ -f /run/secrets/pipcert ]; then export PIP_CERT=/run/secrets/pipcert; fi; \
    pip install --no-cache-dir -r requirements-serve.txt

COPY src/ src/
COPY state/champion/ state/champion/

# least privilege: no root inside the container
RUN useradd --uid 10001 --create-home api && mkdir -p /data && chown api /data
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
# uvicorn reads its worker count from WEB_CONCURRENCY (2 in Docker, 1 on Lambda)
CMD ["uvicorn", "fraudmlops.api:app", "--host", "0.0.0.0", "--port", "8000"]
