# Fraud detection with an MLOps retraining loop

IU International University of Applied Sciences, course **DLBDSMTP01 – Project: From Model to Production**, Task 3 (spotlight: MLOps). Author: Mariana Del Pozo.

The system scores online applications with a **fraud probability** over a REST API, so that reviewers see the riskiest ones first, and it **keeps the model current**. Every weekly batch passes a data contract and a drift check in GitHub Actions. The model is retrained monthly, on input drift, or when live performance drops. A new version is deployed only after it answers correctly over REST, first in a container on the CI runner and then on the live AWS endpoint.

The data is the Bank Account Fraud (BAF) Base dataset (Jesus et al., 2022): one million synthetic bank-account applications over eight months, with real temporal drift. Months 2–7 are replayed as monthly releases, and six further releases inject controlled dataset shifts so that every retraining trigger is exercised (`docs/DATA_CARD.md`).

> The model supports reviewers; it never rejects an application on its own.

## Architecture

```mermaid
flowchart LR
    P[Application source] -->|weekly batch, parquet| I[(data/incoming/applications)]
    C[Case outcomes] -->|labels, 1 week later| O[(data/incoming/outcomes)]
    I --> GA
    O --> GA
    subgraph GA[GitHub Actions: mlops-pipeline]
      Q[Gate: checksum + data contract] -->|fail| QU[(data/quarantine)]
      Q --> D[Drift check: PSI per feature + score] --> T{Trigger?\n1 month elapsed\ndrift\nperformance drop}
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
      SM[(SSM Parameter Store\nSecureString)] --> API
      API --> CWL[CloudWatch Logs, alarms, dashboard]
    end
    API -->|probability + risk band| CW[Caseworker review queue]
    API --> M[Prometheus /metrics]
    API --> L[(Prediction log\npseudonymised)]
    L --> D
```

## Quick start

Python 3.12. Each step is one `make` target (`make help` lists them):

```bash
make setup        # venv + pinned dependencies
make data         # download BAF Base (Kaggle, pinned version 2; needs ~/.kaggle/kaggle.json),
                  #   verify SHA-256, validate the data contract, write data/raw/base.parquet
make eda          # execute notebooks/01_eda.ipynb  -> docs/figures/eda_*.png
make select       # execute notebooks/02_model_selection.ipynb -> docs/results/model_selection.*
make simulate     # the whole simulated year (~3 min): 48 weekly batches, drift checks, retraining,
                  #   live API hot-reloaded and checked over REST every month -> reports/
make experiment   # 6 retraining policies x 5 seeds (~25 min) -> docs/results/experiment_*
make test         # pytest (unit, API, contract, quarantine, end-to-end pipeline)
make docker       # API image with the current champion baked in
```

`make simulate` is deterministic: two runs give identical events, weekly metrics and summary. CI never downloads from Kaggle. It runs on the committed, checksummed derived data (`data/history/`, `data/incoming/`), so a pipeline run depends only on this repository.

Production-like stack (API + MLflow UI with login + Prometheus), all bound to localhost:

```bash
python scripts/make_env.py          # writes .env with fresh secrets, prints your API keys once
docker compose up -d --build
open http://localhost:8000/docs     # interactive OpenAPI docs
open http://localhost:5000          # MLflow (user admin, password in .env)
open http://localhost:9090          # Prometheus
```

Score one application (the request schema is generated from the data contract's ranges):

```bash
python scripts/smoke_test.py --url http://localhost:8000 --key "$CASEWORKER_KEY"
# PASS: predict returns 200 ... response: {"application_id": "SMOKE-TEST-1", "fraud_probability": 0.0018,
#   "risk_band": "low", "model_version": 20, ...}
```

Deploy to AWS (infrastructure as code, AWS CDK in Python, `infra/`):

```bash
cd infra && pip install -r requirements.txt && npm install -g aws-cdk@2.1151.0
cdk bootstrap                                  # once per account/region
cdk deploy FraudGithubOidc                     # once: GitHub OIDC deploy role (no AWS keys in GitHub)
cdk deploy FraudApi                            # API Gateway + Lambda container + alarms
cdk deploy FraudBudget -c budgetEmail=you@example.org   # once: email alert at $1/month
cd .. && python scripts/aws_keys.py            # issue API keys; only hashes go to an SSM SecureString
gh variable set AWS_DEPLOY_ROLE_ARN --body <DeployRoleArn output>
gh secret set FRAUD_SMOKE_KEY < .aws-smoke-key # lets CI smoke-test the live endpoint
```

From then on every promoted model is rolled out by `deploy-aws.yml` and checked on the live URL.

Live endpoint (us-east-2): `https://h7fji1em17.execute-api.us-east-2.amazonaws.com` (`/docs` for the OpenAPI page; scoring needs an API key). The stack is sized for the free tier: key hashes in an SSM SecureString instead of Secrets Manager, only the last 3 images kept in ECR, and an AWS Budget that emails at $1 a month. `cdk destroy FraudApi FraudGithubOidc` removes it.

## Model development lifecycle

| Stage | Where | Output |
|---|---|---|
| Ingest | `src/fraudmlops/ingest.py` | pinned download, SHA-256 in `data/manifest.json`, pandera contract (`contract.py`), typed parquet; idempotent |
| Explore | `notebooks/01_eda.ipynb` | imbalance, missing-value sentinels, monthly drift (PSI), univariate signal, leakage check, fairness groups; ends with hypotheses H1–H3 |
| Select | `notebooks/02_model_selection.ipynb`, `select.py` | temporal validation, 5 candidates, paired bootstrap CIs, MLflow runs, `selected_model.json` |
| Document | `docs/DATA_CARD.md`, `docs/MODEL_CARD.md` | data provenance and shifts; model, metrics, hypotheses, fairness, limits |
| Operate | `pipeline.py`, `api.py`, workflows | gate → score → monitor → retrain → promote → deploy → REST check |

## How each step of the task is met

| Task step | Implementation |
|---|---|
| 1 Architecture | Diagram above; `src/fraudmlops/` modules map 1:1 to its boxes |
| 2 Data | BAF Base, ingested with a checksum manifest and a data contract; history = months 0–1, releases 1–6 = months 2–7, releases 7–12 = unreleased rows of months 5–7 with one controlled shift each (`baf.py`, `drift_injection.py`). Every application appears once in the year; labels arrive one week late |
| 3 Model | `select.py` / `model.py`: scikit-learn HistGradientBoosting chosen over a prior baseline, logistic regression and a random forest; recall at 5 % FPR (the BAF benchmark metric), PR-AUC, ROC-AUC, Brier score, latency, FPR ratio by age |
| 4 REST API | `api.py`: FastAPI with OpenAPI 3 spec, request schema generated from the contract ranges, single + batch scoring, one Docker image for local, compose and AWS Lambda |
| 5 Monitoring | MLflow tracking + model registry (alias `champion`); weekly PSI drift; live PR-AUC, recall at 5 % FPR and a **fairness monitor** (FPR ratio by age) once labels arrive; Prometheus metrics; Plotly report |
| 5 Data quality | every batch is checked against its manifest checksum and the data contract before scoring; a failing batch is quarantined (`data/quarantine/`), logged to MLflow and the job summary, never scored or trained on (`tests/test_pipeline.py`) |
| 5 Access control | `security.py`: role-based API keys (caseworker / auditor / admin), only SHA-256 hashes stored, constant-time comparison, HMAC-pseudonymised IDs in the prediction log, MLflow behind basic auth, localhost-only ports, non-root containers, secrets only in `.env` / GitHub Secrets, models serialised with skops (no pickle code execution) |
| 6 MLOps | `.github/workflows/mlops-pipeline.yml`: triggered by new data, monthly cron or manually; retrains after **one month**, on **data drift** or on a **live performance drop**; promotion gate; registry; image build; **REST smoke test before publishing**; AWS redeploy and **smoke test of the live endpoint** (`deploy-aws.yml`); state committed back to the repo |
| 6 Year simulation | twelve monthly data pushes, each caught by GitHub Actions, plus `simulate-year.yml` / `make simulate` for a one-command rerun |
| 7 Cloud | AWS CDK (`infra/`): API Gateway HTTP API → Lambda container (arm64) with the AWS Lambda Web Adapter, SSM Parameter Store SecureString for key hashes, CloudWatch Logs as the durable prediction log, alarms + dashboard, GitHub OIDC deploy role; CDK assertion tests check the security properties (`docs/aws_mapping.md`) |

## Retraining policy (`src/fraudmlops/config.py`)

| Trigger | Rule | Why |
|---|---|---|
| Time | 4 weeks since last training | the task's "after one month" |
| Data drift | any feature PSI > 0.20, or prediction-score PSI > 0.20 (2-week cool-down) | the task's "incoming data has changed by a threshold"; 0.20 is slightly more sensitive than the usual 0.25 rule of thumb (Siddiqi, 2006) |
| Performance | live PR-AUC (2-week mean) < 75 % of the champion's holdout PR-AUC | catches concept shift, which leaves inputs unchanged |

Labels arrive one week after an application, so a retrain uses only labelled weeks (rolling 16-week window). A challenger replaces the champion only if its PR-AUC on the two most recent labelled weeks is not worse by more than 0.03.

## Results

### Model selection (validation month 2, 95 % paired bootstrap CIs)

| Candidate | Recall at 5 % FPR | PR-AUC | Brier | Latency |
|---|---|---|---|---|
| Prior baseline | 0.050 | 0.009 | 0.0087 | – |
| Logistic regression | 0.495 [0.467, 0.524] | 0.115 [0.100, 0.134] | 0.141 | 2.1 ms |
| Gradient boosting (defaults) | 0.507 [0.477, 0.536] | 0.121 [0.106, 0.140] | 0.008 | 5.4 ms |
| Random forest | 0.495 [0.465, 0.523] | 0.110 [0.096, 0.127] | 0.020 | 15.2 ms |
| **Gradient boosting (tuned)** | **0.529 [0.500, 0.556]** | **0.129 [0.112, 0.149]** | **0.008** | 7.7 ms |

Rule: the simplest candidate whose paired difference to the best has a CI containing 0. Every simpler candidate is significantly worse (e.g. logistic regression −0.033 [−0.052, −0.013]), so tuned boosting is selected (`docs/MODEL_CARD.md`).

| Hypothesis (from the EDA) | Verdict |
|---|---|
| H1 a tree ensemble beats a linear model | supported for boosting: +0.033 [+0.013, +0.052] recall at 5 % FPR; the random forest does not |
| H2 a frozen model degrades over the real months 2–7 | **not supported**: recall at 5 % FPR 0.529 in month 2, 0.573 in month 7 |
| H3 false-positive rates differ by age | supported: FPR(≥ 50) / FPR(< 50) = 3.82 [3.67, 4.02] |

![Model selection](docs/figures/model_selection.png)

### The simulated year (`make simulate`)

![Frozen vs maintained model](docs/figures/simulation_performance.png)

| | Maintained champion | Frozen model v1 |
|---|---|---|
| Mean weekly PR-AUC, real months (weeks 0–23) | 0.176 | 0.168 |
| Mean weekly PR-AUC, injected shifts (weeks 24–47) | 0.134 | 0.108 |
| Mean weekly recall at 5 % FPR, injected shifts | 0.403 | 0.367 |
| Frauds caught at the 5 % alert budget, whole year | 1,738 of 3,974 | 1,630 of 3,974 |

19 retrains (15 drift, 2 schedule, 2 performance), all promoted; final model v20; the API was reloaded and passed the REST check every month. Both performance retrains came after the concept shift (weeks 38 and 41), which input PSI cannot see. The age FPR ratio stays between about 2 and 4 all year (`docs/figures/simulation_fairness.png`).

The drift trigger fired in 31 of 48 weeks, almost every week of the real months. The EDA explains why: BAF's velocity features move with the calendar (PSI above 1 between months), yet a frozen model does not lose performance on those months (H2). PSI on raw inputs alarms on change that does not matter to the model.

### The same year on GitHub Actions

The twelve monthly releases were pushed to this repository one at a time ([runs](https://github.com/mardelpozo/fraud-detection-mlops/actions/workflows/mlops-pipeline.yml)). Every push ran the pipeline, rebuilt and smoke-tested the container, redeployed to AWS through the OIDC role and smoke-tested the live endpoint: 12 of 12 runs green. The result matches the local run exactly: the same 19 retrains in the same weeks (15 drift, 2 schedule, 2 performance), no quarantined batch, final model v20.

![Pipeline runs on GitHub Actions](docs/figures/actions_pipeline_runs.png)

![One monthly run: pipeline, container smoke test, AWS deploy](docs/figures/actions_run_graph.png)

### Which retraining policy is worth it? (`make experiment`, 5 seeds)

Each seed draws a new subsample, weekly split and injection; the year is replayed in memory with the pipeline's own rules. Mean weekly PR-AUC with a 95 % t-interval across seeds:

![PR-AUC by retraining policy](docs/figures/experiment_policies.png)

| Policy | Whole year | Real months | Injected shifts | Retrains | Paired gain vs frozen |
|---|---|---|---|---|---|
| frozen | 0.146 ± 0.004 | 0.164 ± 0.006 | 0.128 ± 0.011 | 0 | – |
| **time only** | **0.159 ± 0.003** | 0.173 ± 0.003 | 0.145 ± 0.009 | **11** | **+0.013 ± 0.004** |
| drift only | 0.158 ± 0.004 | 0.173 ± 0.003 | 0.144 ± 0.009 | 15 | +0.012 ± 0.005 |
| time + drift | 0.160 ± 0.005 | 0.173 ± 0.003 | 0.148 ± 0.010 | 19 | +0.014 ± 0.005 |
| time + perf. | 0.160 ± 0.005 | 0.173 ± 0.004 | 0.146 ± 0.009 | 12 | +0.014 ± 0.006 |
| time + drift + perf. (deployed) | 0.161 ± 0.004 | 0.173 ± 0.003 | 0.149 ± 0.008 | 19 | +0.015 ± 0.006 |

Retraining helps: every policy beats the frozen model, and the paired intervals exclude zero. Which trigger fires matters much less. Adding the drift trigger to the monthly schedule gains +0.002 ± 0.002, and adding the performance trigger gains +0.001 ± 0.003. Neither is distinguishable from zero, and the drift trigger costs 8 extra retrains a year. On this data a monthly schedule captures nearly all of the benefit. The deployed policy keeps all three triggers because the task asks for them, and because the performance trigger is the only one that reacts to concept shift between scheduled retrains.

## Repository layout

```
src/fraudmlops/   ingest, contract, baf, drift_injection, datasource, model, select, drift, policy,
                  pipeline, api, security, report, simulate, experiment, figures
notebooks/        01_eda, 02_model_selection (jupytext .py + executed .ipynb)
tests/            unit, contract, quarantine, API and end-to-end pipeline tests (pytest)
scripts/          smoke_test.py (REST check), make_env.py (local secrets), aws_keys.py (AWS keys)
infra/            AWS CDK app (FraudApi, FraudGithubOidc) + assertion tests
.github/workflows ci.yml, mlops-pipeline.yml, deploy-aws.yml, simulate-year.yml
docs/             data card, model card, AWS notes, figures/, results/ (every number in this README)
monitoring/       MLflow (basic-auth) image, Prometheus config
data/             manifest.json, history/ (model v1), incoming/ (weekly batches), LICENSE
state/            MLflow store + registry, champion model, drift reference (written by CI)
```

## Limitations

- **Synthetic data.** BAF is generated (CTGAN plus noise) from a real bank's data. Absolute metric values do not transfer to a real portal; the relative behaviour (frozen vs maintained, policy vs policy) is the point.
- **Injected shifts are designed.** Releases 7–12 test the loop against shifts of a known type and size (`docs/results/injection_check.csv`); real shifts are mixed and gradual.
- **Labels.** The simulation assumes every outcome is known one week later. Real fraud labels are delayed, incomplete and exist only for reviewed cases (selection bias).
- **Input drift is noisy.** PSI on calendar-driven features fires almost every week (see Results). A production system would drift-test on features the model relies on, or on the score distribution only.
- **Fairness is monitored, not mitigated.** The age FPR ratio is reported every week; reducing it (group-wise thresholds, constrained training) is out of scope.
- **Data versioning.** Data lives in git with a SHA-256 manifest, which is enough at ~20 MB. At larger volumes the same manifest would sit in front of DVC or object storage (S3 with versioning) instead of git.
- **Access.** API keys stand in for an identity provider (OIDC); the role model would stay the same. On Lambda, Prometheus counters are per instance and `/metrics` is not routed; CloudWatch takes that role.
- **Cold start.** The serving image is about 1 GB (scikit-learn, pandas, MLflow), so the first request after Lambda has been idle takes about 20 s; later requests take well under a second. Provisioned concurrency would remove this but is not free.
- **State store.** A git repository is the state store for transparency; a production system would use a hosted MLflow server with object storage.

## Use of AI tools

AI assistance was used for parts of the code and documentation, in line with IU's guideline on AI-supported systems. Every number in this README is produced by the commands above from the files in `docs/results/`.

## Licence

Code: MIT (`LICENSE`). Data derived from BAF: CC BY-NC-SA 4.0, like the source (`data/LICENSE`). The raw `Base.csv` is not redistributed; `make data` downloads it.

## References

- Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R., Gama, J., & Bizarro, P. (2022). Turning the tables: Biased, imbalanced, dynamic tabular datasets for ML evaluation. *NeurIPS 2022 Datasets and Benchmarks Track*. https://arxiv.org/abs/2211.13358
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
- Siddiqi, N. (2006). *Credit risk scorecards: Developing and implementing intelligent credit scoring*. Wiley.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28*.
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys, 46*(4), 44. https://doi.org/10.1145/2523813
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT* '19*, 220–229. https://doi.org/10.1145/3287560.3287596
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM, 64*(12), 86–92. https://doi.org/10.1145/3458723
- Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). A unifying view on dataset shift in classification. *Pattern Recognition, 45*(1), 521–530. https://doi.org/10.1016/j.patcog.2011.06.019
