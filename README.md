# Fraud detection for benefit applications, with an MLOps retraining loop

IU International University of Applied Sciences, course **DLBDSMTP01 – Project: From Model to Production**, Task 3 (spotlight: MLOps).
Author: Mariana Del Pozo.

A government agency receives thousands of online applications for financial support each month. This system scores every application with a **fraud probability** over a REST API, so caseworkers review the riskiest ones first, and it **keeps itself current**: GitHub Actions checks every new batch of applications for data drift, retrains the model every month or as soon as the data shifts, and redeploys it only after the new version proves it answers correctly over REST.

> The model supports caseworkers; it never rejects an application on its own.

## Architecture

```mermaid
flowchart LR
    P[Online application portal] -->|weekly batch, parquet| I[(data/incoming/applications)]
    C[Fraud unit case outcomes] -->|labels, 1 week later| O[(data/incoming/outcomes)]
    I --> GA
    O --> GA
    subgraph GA[GitHub Actions: mlops-pipeline]
      D[Drift check: PSI per feature + score] --> T{Trigger?\n1 month elapsed\ndrift\nperformance drop}
      T -->|yes| TR[Train challenger\nrolling 16 weeks]
      TR --> G{Gate: PR-AUC\nvs champion}
      G -->|pass| R[(MLflow registry\nalias champion)]
      R --> B[Build Docker image\ncode + model]
      B --> S[Smoke test over REST]
      S -->|pass| PUB[(GHCR image vN)]
    end
    PUB --> API[FastAPI service\n/v1/predict]
    API -->|probability + risk band| CW[Caseworker review queue]
    API --> M[Prometheus /metrics]
    API --> L[(Prediction log\npseudonymised)]
    L --> D
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

# whole simulated year in one command (~2 min): data, drift checks, retraining,
# live API hot-reloaded and checked over REST every month, report in reports/
python -m fraudmlops.simulate
open reports/fig_performance.html
```

Production-like stack (API + MLflow UI with login + Prometheus), all bound to localhost:

```bash
python scripts/make_env.py          # writes .env with fresh secrets, prints your API keys once
docker compose up -d --build
open http://localhost:8000/docs     # interactive OpenAPI docs
open http://localhost:5000          # MLflow (user admin, password in .env)
open http://localhost:9090          # Prometheus
```

Score one application:

```bash
curl -s -X POST http://localhost:8000/v1/predict \
  -H "X-API-Key: $CASEWORKER_KEY" -H "Content-Type: application/json" \
  -d '{"application_id":"APP-2027-000123","applicant_age":34,"household_size":3,
       "monthly_income":1200,"requested_amount":900,"prior_applications_12m":0,
       "bank_account_age_months":48,"address_tenure_months":30,"documents_uploaded":4,
       "submission_hour":11,"device_shared_count":0,"form_completion_seconds":800,
       "email_free_provider":false,"phone_verified":true,"employment_status":"employed",
       "region":"R2","programme":"housing"}'
# {"application_id":"APP-2027-000123","fraud_probability":0.0026,"risk_band":"low","model_version":13,...}
```

## How each requirement of the task is met

| Task step | Implementation |
|---|---|
| 1 Architecture | Diagram above; `src/fraudmlops/` modules map 1:1 to its boxes |
| 2 Data | `datasource.py` / `data_gen.py`: seeded synthetic applications (fictional data is allowed by the task), 1,000 per week, ~3–6 % fraud, four scripted real-world shifts. Schema inspired by the Bank Account Fraud suite (Jesus et al., 2022) |
| 3 Model | `model.py`: scikit-learn HistGradientBoosting + logistic-regression baseline; ROC-AUC, **PR-AUC**, Brier score, precision/recall at a 5 % review budget, confusion matrix |
| 4 REST API | `api.py`: FastAPI with OpenAPI 3 spec, typed input validation, single + batch scoring, Docker image |
| 5 Monitoring | MLflow tracking + model registry (`fraud-training`, `fraud-monitoring` experiments, alias `champion`); Prometheus metrics (requests, latency, score distribution, model version); weekly PSI drift; live PR-AUC once labels arrive; Plotly report |
| 5 Access control | `security.py`: role-based API keys (caseworker / auditor / admin), only SHA-256 hashes stored, constant-time comparison, HMAC-pseudonymised applicant IDs in the prediction log, MLflow behind basic auth with default-deny, localhost-only ports, non-root containers, secrets only in `.env` / GitHub Secrets, models serialised with skops (no pickle code execution) |
| 6 MLOps | `.github/workflows/mlops-pipeline.yml`: triggered by new data, monthly cron or manually; retrains after **one month**, on **data drift** (PSI > 0.2) or on a **live performance drop**; promotion gate; registry; image build; **REST smoke test before publishing**; state committed back to the repo |
| 6 Year simulation | Twelve monthly data pushes to this repository, each caught by GitHub Actions (see the Actions tab), plus `simulate-year.yml` / `python -m fraudmlops.simulate` for a one-click rerun |
| 7 Cloud | Not deployed (optional per the task). AWS mapping in `docs/aws_mapping.md` |

## Retraining policy (`src/fraudmlops/config.py`)

| Trigger | Rule | Why |
|---|---|---|
| Time | 4 weeks since last training | the task's "after one month" |
| Data drift | any feature PSI > 0.20, or prediction-score PSI > 0.20 | the task's "incoming data has changed by a threshold"; 0.20 is slightly more sensitive than the usual 0.25 rule of thumb (Siddiqi, 2006) |
| Performance | live PR-AUC (2-week mean) < 75 % of the champion's validation PR-AUC | catches *new fraud patterns* that leave input distributions almost unchanged |

Labels arrive one week after an application (investigation time), so a drift-triggered retrain waits until the first labelled week of the new regime exists. A challenger replaces the champion only if its PR-AUC on the two most recent labelled weeks is not worse by more than 0.03.

## Results of the simulated year

See `reports/summary.json` and `reports/fig_performance.html` (regenerated by every pipeline run). On the local reference run: mean weekly PR-AUC 0.41 for the maintained model vs 0.31 for a frozen month-0 model; after the fraud ring appears (month 8) 0.56 vs 0.28; with a 5 % review budget, caseworkers would have caught 991 instead of 766 of 2,297 fraudulent applications.

## Repository layout

```
src/fraudmlops/   config, data_gen, datasource, model, drift, pipeline, api, security, report, simulate
tests/            unit + API + end-to-end pipeline tests (pytest)
scripts/          smoke_test.py (post-deploy REST check), make_env.py (secrets)
.github/workflows ci.yml, mlops-pipeline.yml, simulate-year.yml
monitoring/       MLflow (basic-auth) image, Prometheus config
data/history/     labelled history used for model v1
data/incoming/    weekly application batches and case outcomes (arrive over the simulated year)
state/            MLflow store + registry, champion model, drift reference, prediction log (written by CI)
```

## Limitations

- Synthetic data: the absolute metric values say nothing about real fraud rates; the *relative* behaviour (frozen vs maintained) is the point.
- The scored applications only have labels for reviewed cases in reality (selection bias); the simulation assumes every outcome becomes known.
- API keys stand in for the agency's identity provider (OIDC); the role model would stay the same.
- A git repository is used as the state store for transparency; a production system would use a hosted MLflow server with S3/Blob artifact storage.

## References

- Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R., Gama, J., & Bizarro, P. (2022). Turning the tables: Biased, imbalanced, dynamic tabular datasets for ML evaluation. *NeurIPS 2022 Datasets and Benchmarks Track*. https://arxiv.org/abs/2211.13358
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
- Siddiqi, N. (2006). *Credit risk scorecards: Developing and implementing intelligent credit scoring*. Wiley.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28*.
