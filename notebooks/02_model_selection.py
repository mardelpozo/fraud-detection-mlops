# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 · Model selection with temporal validation
#
# Tests the hypotheses from `01_eda` and chooses the production model. The protocol lives in
# `src/fraudmlops/select.py` (also runnable as `python -m fraudmlops.select`), so the notebook and the
# pipeline use the same code:
#
# * **Split.** Train on BAF months 0–1, validate on month 2. Hyper-parameters are tuned on an inner
#   split (month 0 → month 1) so month 2 stays untouched until the final comparison.
# * **Candidates.** Prior baseline · logistic regression · gradient boosting (defaults) · random
#   forest · gradient boosting (tuned, 20-configuration randomised search, early stopping).
# * **Primary metric.** Recall at 5 % false-positive rate (BAF benchmark). Secondary: PR-AUC,
#   ROC-AUC, Brier score, latency per request, FPR ratio by age group at the 5 % alert budget.
# * **Uncertainty.** 95 % CIs from 1,000 paired bootstrap resamples of month 2.
# * **Rule.** The simplest candidate that is not significantly worse than the best one: paired bootstrap
#   difference in the primary metric with a 95 % CI that contains 0.
#
# All runs are logged to MLflow (`mlflow/selection.db`, experiment `model-selection`).

# %%
import json
import warnings

import pandas as pd

from fraudmlops import select

warnings.filterwarnings("ignore")
pd.set_option("display.width", 180, "display.max_columns", 30)
res = select.run()

# %% [markdown]
# ## Inner-split tuning of gradient boosting (month 0 → month 1)

# %%
res["search"].head(8).round(4)

# %% [markdown]
# ## Comparison on validation month 2

# %%
cols = ["model", "recall_at_fpr5", "recall_ci_lo", "recall_ci_hi", "pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi",
        "roc_auc", "brier", "recall_at_budget", "fpr_ratio_age", "latency_ms", "fit_seconds", "diff_vs_best",
        "diff_ci_lo", "diff_ci_hi"]
res["table"][cols].round(4)

# %% [markdown]
# ![model selection](../docs/figures/model_selection.png)

# %%
print("selected:", json.dumps(res["selected"], indent=1))

# %% [markdown]
# ## Stability: refit on months 0–2, test on month 3

# %%
res["stability"].round(4)

# %% [markdown]
# ## H2: the selected model frozen after months 0–1
#
# ![frozen model](../docs/figures/h2_frozen_model.png)

# %%
res["h2"].round(4)

# %% [markdown]
# ## Verdicts

# %%
for h, v in res["verdicts"].items():
    print(f"{h}: {'supported' if v['supported'] else 'not supported'} — {v['detail']}")

# %% [markdown]
# ## Discussion
#
# * **H1 (model family).** Supported, with a small margin. Tuned gradient boosting beats logistic
#   regression by about 3 points of recall at 5 % FPR on month 2, and the paired bootstrap interval
#   excludes zero; the rolling check (months 0–2 → 3) keeps the same order. The random forest is not
#   better than the linear model, so "trees win" is too broad: boosting wins. Logistic regression is
#   also poorly calibrated (Brier ≈ 0.14 against ≈ 0.008), because `class_weight="balanced"` inflates
#   its probabilities, and the API returns probabilities, not only a ranking.
# * **Selection.** Tuned boosting is chosen. It is the most complex candidate, but every simpler one is
#   significantly worse on the primary metric (paired 95 % CIs below zero), so the rule does not let a
#   simpler model through. Latency stays in single-digit milliseconds per request.
# * **H2 (temporal degradation).** Not supported on BAF's real months. The frozen model's recall at
#   5 % FPR does not fall from month 2 to month 7; it ends slightly higher, while PR-AUC rises with the
#   prevalence. The real drift that the EDA measured (PSI above 1 for the velocity features) does not,
#   by itself, cost a frozen model performance. Input drift and performance drift are different
#   things, and this result is why the retraining loop does not rely on input PSI alone: the
#   label-based performance trigger, and the injected concept and prior shifts in releases 7–12, test
#   the cases where a frozen model does fail.
# * **H3 (fairness).** Supported. At the 5 % alert budget, applicants aged 50 or over are flagged as
#   false positives almost four times as often as younger applicants. This matches the bias the BAF
#   paper documents for the Base variant. The ratio is therefore monitored every week as a fairness
#   metric (`live_fpr_ratio_age`); mitigation (e.g. group-specific thresholds) is out of scope and
#   listed as a limitation.
