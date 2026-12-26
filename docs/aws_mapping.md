# AWS deployment: what is deployed and why, and the path to a full agency setup

## Deployed (`infra/`, AWS CDK in Python, region us-east-2)

| Concern | Choice | Why |
|---|---|---|
| Compute | AWS Lambda, container image, arm64 (Graviton) | Fraud scoring is bursty, low-volume traffic: pay per request, no idle cost, no servers to patch. Graviton is cheaper per GB-second |
| Same artefact everywhere | The pipeline's Docker image, with the AWS Lambda Web Adapter extension | FastAPI runs unchanged; the image tested in CI is the image in production |
| Edge | API Gateway HTTP API, explicit routes only, throttling 20 req/s (burst 40) | `/metrics` is not routed, so monitoring data is not public; throttling caps cost and abuse |
| Secrets | SSM Parameter Store SecureString (standard tier, AWS-managed KMS key), read at cold start; the function may read only that parameter and decrypt only through SSM | No secrets in the image, the template or plain environment variables; only key *hashes* are stored. Free, unlike Secrets Manager (about $0.40 per secret per month); rotation is a re-run of `scripts/aws_keys.py` |
| Cost control | ECR lifecycle rule keeps the last 3 images in the CDK asset repository; AWS Budget emails at $1 per month (actual or forecast) | every retrain pushes a new ~1 GB image; the stack is meant to run inside the free tier, and `cdk destroy FraudApi` removes it |
| Prediction log | JSON audit line per decision in CloudWatch Logs (pseudonymised applicant ID), 90-day retention | The Lambda file system is ephemeral; logs are durable and queryable with Logs Insights |
| Monitoring | CloudWatch alarms (Lambda errors, throttles, API 5xx, p95 latency > 2 s) to an SNS topic, dashboard | The signals that mean users are being failed |
| CI/CD auth | GitHub OIDC → one IAM role, trusted only for this repository's `production` environment, allowed only to assume the CDK bootstrap roles | No long-lived AWS keys in GitHub |
| Verification | `deploy-aws.yml` runs CDK assertion tests, `cdk deploy`, then the REST smoke test against the live URL | Task step 6: the re-implemented model is still reachable as a service |

## Next steps for a real agency (not built: outside the task's scope)

| Component here | AWS service | Note |
|---|---|---|
| `data/incoming/` parquet batches | Amazon S3 with SSE-KMS, S3 Event Notifications | replaces the git repository as the data store |
| Pipeline compute | SageMaker Pipelines or AWS Batch, EventBridge Scheduler (monthly) | for data volumes beyond a CI runner |
| MLflow tracking + registry | SageMaker managed MLflow | approval status = promotion gate |
| API keys / roles | Amazon Cognito or the agency IdP via an API Gateway JWT authorizer | same caseworker / auditor / admin roles |
| Network | Private API Gateway or an internal ALB in a VPC | the portal and caseworker tools are internal clients |
| Prediction log store | DynamoDB or Aurora | feeds the drift job directly |
| Audit trail | AWS CloudTrail | who changed what |
