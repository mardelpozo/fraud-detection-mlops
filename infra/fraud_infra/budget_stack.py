"""Cost guard: an AWS Budget that emails when actual or forecast monthly cost
passes $1. A stack of its own, deployed once by hand with the address as context
(`cdk deploy FraudBudget -c budgetEmail=you@example.org`), so the address never
enters the repository and CI, which deploys only FraudApi, never touches it."""
from __future__ import annotations

from aws_cdk import Stack
from aws_cdk import aws_budgets as budgets
from constructs import Construct


class BudgetStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, email: str, limit_usd: float = 1,
                 **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        budgets.CfnBudget(self, "CostBudget", budget=budgets.CfnBudget.BudgetDataProperty(
            budget_name="FraudApi-monthly", budget_type="COST", time_unit="MONTHLY",
            budget_limit=budgets.CfnBudget.SpendProperty(amount=limit_usd, unit="USD")),
            notifications_with_subscribers=[
                budgets.CfnBudget.NotificationWithSubscribersProperty(
                    notification=budgets.CfnBudget.NotificationProperty(
                        notification_type=kind, comparison_operator="GREATER_THAN",
                        threshold=100, threshold_type="PERCENTAGE"),
                    subscribers=[budgets.CfnBudget.SubscriberProperty(subscription_type="EMAIL", address=email)])
                for kind in ("ACTUAL", "FORECASTED")])
