"""Lets GitHub Actions deploy to AWS without long-lived access keys.

GitHub's OIDC token proves "this job runs in repo X, in its production
environment" (the deploy job is bound to that GitHub environment, so the token's
subject is repo:X:environment:production; protection rules on the environment,
e.g. "main only" or required reviewers, then also gate AWS access). AWS trusts
that token for exactly one role, and that role may only assume the CDK
bootstrap roles (which hold the actual deploy permissions). Nothing secret is
stored in GitHub except the role ARN, which is not a credential.

Newer repositories get GitHub's immutable subject claims, which add the numeric
owner and repository IDs (repo:owner@ID/name@ID:environment:production) so that a
renamed or re-created repository cannot inherit the trust. Pass that prefix as
`subject_prefix` (repository Settings > Actions > OIDC, or the REST endpoint
/repos/OWNER/REPO/actions/oidc/customization/sub); both forms are then accepted.
"""
from __future__ import annotations

from aws_cdk import CfnOutput, Duration, Stack
from aws_cdk import aws_iam as iam
from constructs import Construct

GITHUB_ISSUER = "token.actions.githubusercontent.com"


class GithubOidcStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, repo: str, environment: str = "production",
                 existing_provider_arn: str | None = None, subject_prefix: str | None = None,
                 **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        subjects = [f"repo:{repo}:environment:{environment}"]
        if subject_prefix:
            subjects.append(f"{subject_prefix}:environment:{environment}")
        subjects = subjects[0] if len(subjects) == 1 else subjects

        if existing_provider_arn:  # an account can hold only one provider per issuer
            provider = iam.OpenIdConnectProvider.from_open_id_connect_provider_arn(
                self, "GithubProvider", existing_provider_arn)
        else:
            provider = iam.OpenIdConnectProvider(
                self, "GithubProvider", url=f"https://{GITHUB_ISSUER}", client_ids=["sts.amazonaws.com"])

        role = iam.Role(
            self,
            "DeployRole",
            description=f"GitHub Actions deploy role for {repo} (environment {environment})",
            max_session_duration=Duration.hours(1),
            assumed_by=iam.WebIdentityPrincipal(
                provider.open_id_connect_provider_arn,
                conditions={
                    "StringEquals": {
                        f"{GITHUB_ISSUER}:aud": "sts.amazonaws.com",
                        f"{GITHUB_ISSUER}:sub": subjects,
                    },
                },
            ),
        )
        # least privilege: only hop into the CDK bootstrap roles of this account/region
        role.add_to_policy(iam.PolicyStatement(
            actions=["sts:AssumeRole"],
            resources=[f"arn:aws:iam::{self.account}:role/cdk-hnb659fds-*-{self.account}-{self.region}"],
        ))
        CfnOutput(self, "DeployRoleArn", value=role.role_arn,
                  description="Set as the GitHub repository variable AWS_DEPLOY_ROLE_ARN")
