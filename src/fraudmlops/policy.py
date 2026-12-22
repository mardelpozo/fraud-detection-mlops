"""The retraining decision, in one place. Used by the production pipeline
(all triggers on) and by the policy experiment (triggers switched on/off)."""
from __future__ import annotations

from dataclasses import dataclass

from .config import POLICY


@dataclass(frozen=True)
class Triggers:
    schedule: bool = True      # task sheet: "after a given time (one month)"
    drift: bool = True         # task sheet: "after the incoming data has changed by a threshold"
    performance: bool = True   # added: label-based alert for concept drift
    name: str = "time + drift + performance"


ALL = Triggers()


def decide(week: int, last_trained: int, pending_drift_since: int | None, perf_alert: bool,
           t: Triggers = ALL) -> str | None:
    """Return the reason to retrain at `week`, or None."""
    since = week - last_trained
    if t.performance and perf_alert and since >= POLICY.drift_cooldown_weeks:
        return "performance"
    if (t.drift and pending_drift_since is not None
            and week - POLICY.label_delay_weeks >= pending_drift_since   # labelled drifted data exists
            and since >= POLICY.drift_cooldown_weeks):
        return "drift"
    if t.schedule and since >= POLICY.retrain_every_weeks:
        return "schedule"
    return None
