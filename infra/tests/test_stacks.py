"""Infrastructure tests: assert the security- and reliability-relevant properties
of the synthesized CloudFormation templates (no AWS account needed)."""
import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Match, Template
from fraud_infra.api_stack import ROUTES, FraudApiStack
from fraud_infra.github_oidc_stack import GithubOidcStack

ENV = cdk.Environment(account="111111111111", region="us-east-2")


@pytest.fixture(scope="module")
def api_template() -> Template:
    return Template.from_stack(FraudApiStack(cdk.App(), "TestApi", env=ENV))


@pytest.fixture(scope="module")
def oidc_template() -> Template:
    return Template.from_stack(GithubOidcStack(cdk.App(), "TestOidc", env=ENV, repo="owner/repo"))


def test_lambda_is_arm64_container_with_secret_reference(api_template):
    api_template.has_resource_properties("AWS::Lambda::Function", {
        "PackageType": "Image",
        "Architectures": ["arm64"],
        "Environment": {"Variables": Match.object_like({
            "FRAUD_SECRET_PARAM": "/fraud-api/secrets",
            "FRAUD_AUDIT_STDOUT": "1",
        })},
    })


def test_secrets_read_from_one_parameter_and_no_secrets_manager(api_template):
    """Free tier: SSM SecureString, read-only on exactly one parameter."""
    assert not api_template.find_resources("AWS::SecretsManager::Secret")
    api_template.has_resource_properties("AWS::IAM::Policy", {"PolicyDocument": {"Statement": Match.array_with([
        Match.object_like({"Action": "ssm:GetParameter",
                           "Resource": {"Fn::Join": ["", Match.array_with([Match.string_like_regexp(
                               "parameter/fraud-api/secrets")])]}}),
        Match.object_like({"Action": "kms:Decrypt", "Condition": {"StringEquals": {
            "kms:ViaService": "ssm.us-east-2.amazonaws.com"}}}),
    ])}})


def test_asset_repository_keeps_last_three_images(api_template):
    res = api_template.find_resources("Custom::AWS")
    assert len(res) == 1
    create = str(next(iter(res.values()))["Properties"]["Create"])
    assert "putLifecyclePolicy" in create and "imageCountMoreThan" in create and "countNumber" in create


def test_budget_is_a_separate_stack_ci_does_not_deploy():
    from fraud_infra.budget_stack import BudgetStack
    assert not Template.from_stack(FraudApiStack(cdk.App(), "NoBudget", env=ENV)).find_resources(
        "AWS::Budgets::Budget")
    t = Template.from_stack(BudgetStack(cdk.App(), "Budget", env=ENV, email="a@example.org"))
    t.has_resource_properties("AWS::Budgets::Budget", {"Budget": Match.object_like({
        "BudgetLimit": {"Amount": 1, "Unit": "USD"}, "TimeUnit": "MONTHLY"})})


def test_no_secret_values_in_lambda_environment(api_template):
    for fn in api_template.find_resources("AWS::Lambda::Function").values():
        env = fn["Properties"].get("Environment", {}).get("Variables", {})
        assert "FRAUD_API_KEYS" not in env and "FRAUD_PSEUDONYM_KEY" not in env


def test_only_public_routes_exposed(api_template):
    routes = {r["Properties"]["RouteKey"] for r in api_template.find_resources("AWS::ApiGatewayV2::Route").values()}
    assert routes == {f"{m.value} {p}" for m, p in ROUTES}
    assert not any("/metrics" in r for r in routes)


def test_stage_is_throttled(api_template):
    api_template.has_resource_properties("AWS::ApiGatewayV2::Stage", {
        "DefaultRouteSettings": {"ThrottlingRateLimit": 20, "ThrottlingBurstLimit": 40},
    })


def test_alarms_and_log_retention(api_template):
    api_template.resource_count_is("AWS::CloudWatch::Alarm", 4)
    api_template.has_resource_properties("AWS::Logs::LogGroup", {"RetentionInDays": 90})


def test_deploy_role_trusts_only_production_environment_of_repo(oidc_template):
    oidc_template.has_resource_properties("AWS::IAM::Role", {
        "AssumeRolePolicyDocument": {"Statement": [Match.object_like({
            "Action": "sts:AssumeRoleWithWebIdentity",
            "Condition": {"StringEquals": {
                "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
                "token.actions.githubusercontent.com:sub": "repo:owner/repo:environment:production",
            }},
        })]},
    })


def test_deploy_role_accepts_immutable_subject_of_the_same_environment():
    t = Template.from_stack(GithubOidcStack(cdk.App(), "TestOidc2", env=ENV, repo="owner/repo",
                                            subject_prefix="repo:owner@1/repo@2"))
    t.has_resource_properties("AWS::IAM::Role", {"AssumeRolePolicyDocument": {"Statement": [Match.object_like({
        "Condition": {"StringEquals": Match.object_like({"token.actions.githubusercontent.com:sub": [
            "repo:owner/repo:environment:production", "repo:owner@1/repo@2:environment:production"]})}})]}})


def test_deploy_role_can_only_assume_cdk_roles(oidc_template):
    oidc_template.has_resource_properties("AWS::IAM::Policy", {
        "PolicyDocument": {"Statement": [{
            "Action": "sts:AssumeRole",
            "Effect": "Allow",
            "Resource": "arn:aws:iam::111111111111:role/cdk-hnb659fds-*-111111111111-us-east-2",
        }]},
    })
