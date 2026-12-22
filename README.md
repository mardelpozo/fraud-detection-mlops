# Fraud detection for benefit applications, with an MLOps retraining loop

IU International University of Applied Sciences, course **DLBDSMTP01 – Project: From Model to Production**, Task 3 (spotlight: MLOps).
Author: Mariana Del Pozo.

A government agency receives thousands of online applications for financial support each month. This system scores every application with a **fraud probability** over a REST API, so caseworkers review the riskiest ones first, and it **keeps itself current**: GitHub Actions checks every new batch of applications for data drift, retrains the model every month or as soon as the data shifts, and redeploys it only after the new version proves it answers correctly over REST, first in a container on the CI runner and then on the live AWS endpoint.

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
      PUB --> CDK[cdk deploy via OIDC role]
      CDK --> LS[Smoke test live AWS URL]
    end
    CDK --> AWS
    subgraph AWS[AWS us-east-2]
      AG[API Gateway HTTP API\nthrottled, explicit routes] --> API[Lambda arm64 container\nFastAPI /v1/predict]
      SM[(Secrets Manager)] --> API
      API --> CWL[CloudWatch Logs, alarms, dashboard]
    end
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

Deploy to AWS (infrastructure as code, AWS CDK in Python, `infra/`):

```bash
cd infra && pip install -r requirements.txt && npm install -g aws-cdk@2.1151.0
cdk bootstrap                                  # once per account/region
cdk deploy FraudGithubOidc                     # once: GitHub OIDC deploy role (no AWS keys in GitHub)
cdk deploy FraudApi                            # API Gateway + Lambda container + Secrets Manager + alarms
cd .. && python scripts/aws_keys.py            # issue API keys; only hashes go to Secrets Manager
gh variable set AWS_DEPLOY_ROLE_ARN --body <DeployRoleArn output>
gh secret set FRAUD_SMOKE_KEY < .aws-smoke-key # lets CI smoke-test the live endpoint
```

From then on every promoted model is rolled out by `deploy-aws.yml` and checked on the live URL.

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
| 4 REST API | `api.py`: FastAPI with OpenAPI 3 spec, typed input validation, single + batch scoring, one Docker image for local, compose and AWS Lambda |
| 5 Monitoring | MLflow tracking + model registry (`fraud-training`, `fraud-monitoring` experiments, alias `champion`); Prometheus metrics (requests, latency, score distribution, model version); weekly PSI drift; live PR-AUC once labels arrive; Plotly report |
| 5 Access control | `security.py`: role-based API keys (caseworker / auditor / admin), only SHA-256 hashes stored, constant-time comparison, HMAC-pseudonymised applicant IDs in the prediction log, MLflow behind basic auth with default-deny, localhost-only ports, non-root containers, secrets only in `.env` / GitHub Secrets, models serialised with skops (no pickle code execution) |
| 6 MLOps | `.github/workflows/mlops-pipeline.yml`: triggered by new data, monthly cron or manually; retrains after **one month**, on **data drift** (PSI > 0.2) or on a **live performance drop**; promotion gate; registry; image build; **REST smoke test before publishing**; AWS redeploy and **smoke test of the live endpoint** (`deploy-aws.yml`); state committed back to the repo |
| 6 Year simulation | Twelve monthly data pushes to this repository, each caught by GitHub Actions (see the Actions tab), plus `simulate-year.yml` / `python -m fraudmlops.simulate` for a one-click rerun |
| 7 Cloud | Deployed on AWS with the CDK (`infra/`): API Gateway HTTP API → Lambda container (arm64) with the AWS Lambda Web Adapter, Secrets Manager, CloudWatch Logs as the durable prediction log, four alarms + dashboard, GitHub OIDC deploy role. CDK assertion tests check the security properties of the templates. Design reasoning and the path to a full agency setup in `docs/aws_mapping.md` |

## Retraining policy (`src/fraudmlops/config.py`)

| Trigger | Rule | Why |
|---|---|---|
| Time | 4 weeks since last training | the task's "after one month" |
| Data drift | any feature PSI > 0.20, or prediction-score PSI > 0.20 | the task's "incoming data has changed by a threshold"; 0.20 is slightly more sensitive than the usual 0.25 rule of thumb (Siddiqi, 2006) |
| Performance | live PR-AUC (2-week mean) < 75 % of the champion's validation PR-AUC | catches *new fraud patterns* that leave input distributions almost unchanged |

Labels arrive one week after an application (investigation time), so a drift-triggered retrain waits until the first labelled week of the new regime exists. A challenger replaces the champion only if its PR-AUC on the two most recent labelled weeks is not worse by more than 0.03.

## Results of the simulated year

See `reports/summary.json` and `reports/fig_performance.html` (regenerated by every pipeline run). On the local reference run: mean weekly PR-AUC 0.41 for the maintained model vs 0.31 for a frozen month-0 model; after the fraud ring appears (month 8) 0.56 vs 0.28; with a 5 % review budget, caseworkers would have caught 991 instead of 766 of 2,297 fraudulent applications.

### Which retraining policy is worth it? (5 seeds)

`python -m fraudmlops.experiment` replays the year in memory with the pipeline's exact rules for five policies and five random seeds (data and model), and reports the mean with a 95 % t-interval across seeds (`docs/results/`).

![PR-AUC by retraining policy](docs/results/experiment_policies.png)

| Policy | Mean PR-AUC | After fraud ring | Recall at 5 % budget | Retrains |
|---|---|---|---|---|
| frozen | 0.297 ± 0.013 | 0.288 ± 0.029 | 0.326 ± 0.010 | 0 |
| time only | 0.404 ± 0.012 | 0.544 ± 0.027 | 0.425 ± 0.012 | 11 |
| drift only | 0.324 ± 0.034 | 0.350 ± 0.078 | 0.350 ± 0.029 | 5.4 |
| **time + drift** | **0.417 ± 0.005** | **0.575 ± 0.012** | **0.440 ± 0.007** | 13 |
| time + drift + perf. | 0.417 ± 0.005 | 0.575 ± 0.012 | 0.440 ± 0.007 | 13 |

Paired by seed: time + drift gains +0.120 ± 0.012 PR-AUC over the frozen model and +0.013 ± 0.010 over the schedule alone, so the drift trigger adds a small but consistent benefit on top of the monthly retrain. Drift alone is not enough (+0.028 ± 0.032, interval includes zero): the fraud ring changes *who* commits fraud more than *what applications look like*, so only regular retraining on fresh labels catches it. The performance trigger never fired in these runs because the schedule already retrained first; it stays as a safety net for longer schedules.

## Repository layout

```
src/fraudmlops/   config, data_gen, datasource, model, drift, policy, pipeline, api, security, report, simulate, experiment
tests/            unit + API + end-to-end pipeline tests (pytest)
scripts/          smoke_test.py (post-deploy REST check), make_env.py (local secrets), aws_keys.py (AWS keys)
infra/            AWS CDK app (FraudApi, FraudGithubOidc stacks) + assertion tests
.github/workflows ci.yml, mlops-pipeline.yml, deploy-aws.yml, simulate-year.yml
docs/             AWS design notes, retraining-policy experiment results
monitoring/       MLflow (basic-auth) image, Prometheus config
data/history/     labelled history used for model v1
data/incoming/    weekly application batches and case outcomes (arrive over the simulated year)
state/            MLflow store + registry, champion model, drift reference, prediction log (written by CI)
```

## Limitations

- Synthetic data: the absolute metric values say nothing about real fraud rates; the *relative* behaviour (frozen vs maintained) is the point.
- The scored applications only have labels for reviewed cases in reality (selection bias); the simulation assumes every outcome becomes known.
- API keys stand in for the agency's identity provider (OIDC); the role model would stay the same.
- On Lambda, Prometheus counters are per instance and `/metrics` is deliberately not routed; CloudWatch metrics and the JSON audit lines in CloudWatch Logs take that role in the cloud.
- A git repository is used as the state store for transparency; a production system would use a hosted MLflow server with S3/Blob artifact storage.

## References

- Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R., Gama, J., & Bizarro, P. (2022). Turning the tables: Biased, imbalanced, dynamic tabular datasets for ML evaluation. *NeurIPS 2022 Datasets and Benchmarks Track*. https://arxiv.org/abs/2211.13358
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
- Siddiqi, N. (2006). *Credit risk scorecards: Developing and implementing intelligent credit scoring*. Wiley.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28*.
