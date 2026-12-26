"""Production serving stack for the fraud-scoring API on AWS.

    client --HTTPS--> API Gateway (HTTP API, throttled, explicit routes)
                         |
                         v
                  Lambda (container image, arm64)  --reads-->  SSM Parameter Store
                  FastAPI + uvicorn behind the       SecureString (API-key
                  AWS Lambda Web Adapter              hashes, pseudonym key)
                         |
                         v
                  CloudWatch Logs (audit lines) + alarms -> SNS

Design choices (see docs/aws_mapping.md for the reasoning):
- The image is the same one the pipeline smoke-tests in Docker: code + champion
  model baked in, so a deploy is one immutable artefact and rollback is a redeploy
  of the previous commit.
- Serverless: an agency fraud check is bursty, low-volume traffic; Lambda costs
  nothing when idle and scales out without capacity planning.
- Only the public API routes are exposed. /metrics (Prometheus) is not routed, so
  monitoring data is not reachable from the internet.
- Secrets never enter the image, the template or plain environment variables; the
  function reads them at cold start with a least-privilege grant.
- Free-tier first: SSM SecureString (standard tier, AWS-managed key) instead of
  Secrets Manager; a lifecycle rule keeps only the last 3 images in the CDK asset
  repository; an optional AWS Budget emails when monthly cost passes $1.
"""
from __future__ import annotations

import json
from pathlib import Path

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
)
from aws_cdk import aws_apigatewayv2 as apigw
from aws_cdk import aws_budgets as budgets
from aws_cdk import aws_cloudwatch as cw
from aws_cdk import aws_cloudwatch_actions as cw_actions
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as subs
from aws_cdk import custom_resources as cr
from aws_cdk.aws_apigatewayv2_integrations import HttpLambdaIntegration
from constructs import Construct

REPO_ROOT = Path(__file__).resolve().parents[2]

# public surface of the API: (method, path)
ROUTES = [
    (apigw.HttpMethod.GET, "/health"),
    (apigw.HttpMethod.POST, "/v1/predict"),
    (apigw.HttpMethod.POST, "/v1/predict/batch"),
    (apigw.HttpMethod.GET, "/v1/model"),
    (apigw.HttpMethod.POST, "/admin/reload"),
    (apigw.HttpMethod.GET, "/docs"),
    (apigw.HttpMethod.GET, "/openapi.json"),
]


SECRET_PARAMETER = "/fraud-api/secrets"  # SecureString written by scripts/aws_keys.py
KEEP_IMAGES = 3                          # images kept in the CDK asset repository


class FraudApiStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, alarm_email: str | None = None,
                 budget_email: str | None = None, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        log_group = logs.LogGroup(
            self,
            "ApiLogs",
            retention=logs.RetentionDays.THREE_MONTHS,
            removal_policy=RemovalPolicy.DESTROY,
        )

        # --- compute: the pipeline's Docker image, built for arm64 (Graviton)
        fn = lambda_.DockerImageFunction(
            self,
            "ApiFunction",
            description="Benefit-application fraud scoring (FastAPI)",
            code=lambda_.DockerImageCode.from_image_asset(
                str(REPO_ROOT),
                platform=ecr_assets.Platform.LINUX_ARM64,
            ),
            architecture=lambda_.Architecture.ARM_64,
            memory_size=2048,
            timeout=Duration.seconds(29),  # API Gateway's own integration limit is 30 s
            log_group=log_group,
            environment={
                "FRAUD_SECRET_PARAM": SECRET_PARAMETER,
                "FRAUD_PRED_LOG": "/tmp/predictions.db",  # only writable path on Lambda
                "FRAUD_AUDIT_STDOUT": "1",  # durable prediction log = CloudWatch Logs
                "WEB_CONCURRENCY": "1",  # one request per Lambda instance anyway
                "AWS_LWA_READINESS_CHECK_TIMEOUT_SECONDS": "25",
            },
        )
        # least privilege: read this one parameter, decrypt only through SSM
        fn.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[self.format_arn(service="ssm", resource="parameter",
                                       resource_name=SECRET_PARAMETER.lstrip("/"))]))
        fn.add_to_role_policy(iam.PolicyStatement(
            actions=["kms:Decrypt"], resources=["*"],
            conditions={"StringEquals": {"kms:ViaService": f"ssm.{self.region}.amazonaws.com"}}))

        # --- cost: keep only the last KEEP_IMAGES images in the CDK asset repository
        # (every retrain pushes a new ~1 GB image; ECR storage is billed per GB-month)
        repo_name = f"cdk-hnb659fds-container-assets-{self.account}-{self.region}"
        policy = json.dumps({"rules": [{
            "rulePriority": 1, "description": f"keep the last {KEEP_IMAGES} images",
            "selection": {"tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": KEEP_IMAGES},
            "action": {"type": "expire"}}]})
        call = cr.AwsSdkCall(service="ECR", action="putLifecyclePolicy",
                             parameters={"repositoryName": repo_name, "lifecyclePolicyText": policy},
                             physical_resource_id=cr.PhysicalResourceId.of(f"{repo_name}-lifecycle"))
        cr.AwsCustomResource(
            self, "AssetRepoLifecycle", on_create=call, on_update=call,
            policy=cr.AwsCustomResourcePolicy.from_statements([iam.PolicyStatement(
                actions=["ecr:PutLifecyclePolicy"],
                resources=[self.format_arn(service="ecr", resource="repository", resource_name=repo_name)])]),
            install_latest_aws_sdk=False)

        # --- cost alarm: email when actual or forecast monthly cost passes $1 (address from context only)
        if budget_email:
            budgets.CfnBudget(self, "CostBudget", budget=budgets.CfnBudget.BudgetDataProperty(
                budget_name=f"{construct_id}-monthly", budget_type="COST", time_unit="MONTHLY",
                budget_limit=budgets.CfnBudget.SpendProperty(amount=1, unit="USD")),
                notifications_with_subscribers=[
                    budgets.CfnBudget.NotificationWithSubscribersProperty(
                        notification=budgets.CfnBudget.NotificationProperty(
                            notification_type=kind, comparison_operator="GREATER_THAN",
                            threshold=100, threshold_type="PERCENTAGE"),
                        subscribers=[budgets.CfnBudget.SubscriberProperty(
                            subscription_type="EMAIL", address=budget_email)])
                    for kind in ("ACTUAL", "FORECASTED")])

        # --- edge: HTTP API with explicit routes and throttling
        api = apigw.HttpApi(
            self,
            "HttpApi",
            description="Fraud-scoring REST API",
            create_default_stage=False,
        )
        integration = HttpLambdaIntegration("ApiIntegration", fn)
        for method, path in ROUTES:
            api.add_routes(path=path, methods=[method], integration=integration)
        stage = apigw.HttpStage(
            self,
            "DefaultStage",
            http_api=api,
            stage_name="$default",
            auto_deploy=True,
            throttle=apigw.ThrottleSettings(rate_limit=20, burst_limit=40),
        )

        # --- monitoring: alarms on the signals that mean "the service is failing users"
        topic = sns.Topic(self, "AlarmTopic", display_name="Fraud API alarms")
        if alarm_email:
            topic.add_subscription(subs.EmailSubscription(alarm_email))
        period = Duration.minutes(5)
        alarms = {
            "LambdaErrors": fn.metric_errors(period=period, statistic="Sum").create_alarm(
                self, "LambdaErrorsAlarm", threshold=1, evaluation_periods=1,
                alarm_description="Unhandled errors in the scoring function",
                treat_missing_data=cw.TreatMissingData.NOT_BREACHING),
            "LambdaThrottles": fn.metric_throttles(period=period, statistic="Sum").create_alarm(
                self, "LambdaThrottlesAlarm", threshold=1, evaluation_periods=1,
                alarm_description="Requests rejected because the account concurrency limit was hit",
                treat_missing_data=cw.TreatMissingData.NOT_BREACHING),
            "Api5xx": stage.metric_server_error(period=period, statistic="Sum").create_alarm(
                self, "Api5xxAlarm", threshold=1, evaluation_periods=1,
                alarm_description="API returned 5xx to clients",
                treat_missing_data=cw.TreatMissingData.NOT_BREACHING),
            "ApiLatencyP95": stage.metric_latency(period=period, statistic="p95").create_alarm(
                self, "ApiLatencyAlarm", threshold=2000, evaluation_periods=3,
                alarm_description="p95 end-to-end latency above 2 s for 15 minutes",
                treat_missing_data=cw.TreatMissingData.NOT_BREACHING),
        }
        for alarm in alarms.values():
            alarm.add_alarm_action(cw_actions.SnsAction(topic))

        cw.Dashboard(
            self,
            "Dashboard",
            dashboard_name=f"{construct_id}-serving",
            widgets=[[
                cw.GraphWidget(title="Requests and 5xx", left=[stage.metric_count(period=period),
                                                             stage.metric_server_error(period=period)]),
                cw.GraphWidget(title="Latency p50 / p95 (ms)",
                               left=[stage.metric_latency(period=period, statistic="p50"),
                                     stage.metric_latency(period=period, statistic="p95")]),
                cw.GraphWidget(title="Lambda errors / throttles",
                               left=[fn.metric_errors(period=period), fn.metric_throttles(period=period)]),
            ]],
        )

        CfnOutput(self, "ApiUrl", value=api.api_endpoint, description="Base URL of the fraud-scoring API")
        CfnOutput(self, "SecretParameter", value=SECRET_PARAMETER)
        CfnOutput(self, "FunctionName", value=fn.function_name)
        CfnOutput(self, "AlarmTopicArn", value=topic.topic_arn)
