#!/usr/bin/env python3
"""CDK entry point.

    cd infra
    cdk deploy FraudGithubOidc   # once, from an admin session
    cdk deploy FraudApi          # every release (GitHub Actions does this)

Context (cdk.json or -c key=value):
    githubRepo           owner/name allowed to deploy (default mardelpozo/fraud-detection-mlops)
    oidcProviderArn      reuse an existing GitHub OIDC provider in the account
    githubSubjectPrefix  immutable OIDC subject prefix of the repository (repo:owner@ID/name@ID)
    alarmEmail           optional address subscribed to the alarm topic
    budgetEmail          address for the $1/month AWS Budget alert (adds the FraudBudget stack)
"""
import os

import aws_cdk as cdk
from fraud_infra.api_stack import FraudApiStack
from fraud_infra.budget_stack import BudgetStack
from fraud_infra.github_oidc_stack import GithubOidcStack

app = cdk.App()
env = cdk.Environment(
    account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
    region=os.environ.get("CDK_DEFAULT_REGION", "us-east-2"),
)
tags = {"project": "fraud-detection-mlops", "module": "DLBDSMTP01"}

api = FraudApiStack(app, "FraudApi", env=env, alarm_email=app.node.try_get_context("alarmEmail"))
oidc = GithubOidcStack(
    app,
    "FraudGithubOidc",
    env=env,
    repo=app.node.try_get_context("githubRepo") or "mardelpozo/fraud-detection-mlops",
    existing_provider_arn=app.node.try_get_context("oidcProviderArn"),
    subject_prefix=app.node.try_get_context("githubSubjectPrefix"),
)
stacks = [api, oidc]
if app.node.try_get_context("budgetEmail"):  # deployed once by hand; the address stays out of the repo
    stacks.append(BudgetStack(app, "FraudBudget", env=env, email=app.node.try_get_context("budgetEmail")))
for stack in stacks:
    for k, v in tags.items():
        cdk.Tags.of(stack).add(k, v)

app.synth()
