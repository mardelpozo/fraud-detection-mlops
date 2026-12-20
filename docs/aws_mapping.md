# How this design maps onto AWS (not deployed; cloud is optional in the task)

| Component here | AWS service | Note |
|---|---|---|
| `data/incoming/` parquet batches | Amazon S3 (raw / curated prefixes), S3 Event Notifications | SSE-KMS encryption, bucket policy per role |
| GitHub Actions pipeline | GitHub Actions with OIDC role assumption, or SageMaker Pipelines + EventBridge Scheduler (monthly) | no long-lived AWS keys in CI |
| Drift check | SageMaker Model Monitor (data quality) or the same PSI job on AWS Batch/Lambda | |
| MLflow tracking + registry | SageMaker managed MLflow / SageMaker Model Registry | approval status = promotion gate |
| Docker image on GHCR | Amazon ECR (image scanning on push) | |
| FastAPI container | Amazon ECS on Fargate behind an internal ALB, or AWS App Runner | private subnets only |
| API keys / roles | Amazon Cognito or the agency IdP via API Gateway JWT authorizer | same caseworker / auditor / admin roles |
| Secrets (`.env`) | AWS Secrets Manager | rotation |
| Prometheus metrics | Amazon Managed Service for Prometheus + Managed Grafana, CloudWatch alarms | |
| Prediction log | Amazon DynamoDB or Aurora, pseudonymised ID | |
| Audit trail | AWS CloudTrail | who called what |
