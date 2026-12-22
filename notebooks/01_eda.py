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
# # 01 · Exploratory data analysis: Bank Account Fraud (BAF), Base variant
#
# **Problem.** An online application for money (here: a bank-account opening, as a proxy for a
# benefit application) has to be scored for fraud risk so that reviewers see the riskiest cases
# first. Fraud is rare, the label arrives late (after review), and both applicants and fraudsters
# change over time. The model therefore has to rank well at a small alert budget and be kept current.
#
# **Data.** BAF Base (Jesus et al., 2022, NeurIPS Datasets & Benchmarks, arXiv:2211.13358):
# 1,000,000 applications over 8 months, 30 features, generated with a CTGAN trained on real
# Feedzai data, with noise added for privacy. Licence CC BY-NC-SA 4.0.
#
# This notebook answers five questions, then states the hypotheses tested in `02_model_selection`:
# 1. How imbalanced is the label, and does prevalence move over time?
# 2. How are missing values encoded, and is missingness informative?
# 3. Do feature distributions drift from month to month (PSI)?
# 4. Which features carry the most univariate signal?
# 5. Are there leakage or redundancy problems?

# %%
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import roc_auc_score

from fraudmlops import figures as F
from fraudmlops.config import AGE_COL, BINARY, CATEGORICAL, MONTH_COL, NEGATIVE_IS_MISSING, NUMERIC, \
    SENTINEL_MINUS1, TARGET
from fraudmlops.drift import psi_between
from fraudmlops.ingest import load_base

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 40)
df = load_base()
print(f"{len(df):,} rows, {df.shape[1]} columns (device_fraud_count dropped at ingest: constant 0)")

# %% [markdown]
# ## 1 · Class imbalance per month

# %%
per_month = df.groupby(MONTH_COL)[TARGET].agg(rows="size", frauds="sum", fraud_rate="mean")
per_month["fraud_rate_%"] = (100 * per_month["fraud_rate"]).round(3)
display(per_month.drop(columns="fraud_rate"))
print(f"overall fraud rate {100 * df[TARGET].mean():.3f} %  (1 fraud per {1 / df[TARGET].mean():.0f} applications)")

fig = go.Figure()
fig.add_bar(x=per_month.index, y=per_month["rows"] / 1000, name="Applications (thousands)", marker_color="#cfd8e3",
            yaxis="y")
fig.add_scatter(x=per_month.index, y=per_month["fraud_rate_%"], name="Fraud rate (%)", mode="lines+markers",
                line=dict(color=F.VERMILION, width=3), marker=dict(size=9), yaxis="y2")
fig.update_layout(yaxis=dict(title="Applications (thousands)"),
                  yaxis2=dict(title="Fraud rate (%)", overlaying="y", side="right", range=[0, 1.6],
                              tickmode="linear", dtick=0.4, tickformat=".1f", showgrid=False))
fig.update_xaxes(title="BAF month", dtick=1)
F.style(fig, "Fraud is rare (≈1.1 %) and its prevalence rises after month 2")
F.save(fig, "eda_fraud_rate_by_month")
fig.show()

# %% [markdown]
# ## 2 · Missing values are sentinels
#
# BAF encodes missing values as `-1` (and as any negative value for `intended_balcon_amount`),
# not as nulls. The table shows how common each is and whether missingness itself predicts fraud.

# %%
rows = []
for c in SENTINEL_MINUS1 + NEGATIVE_IS_MISSING:
    miss = (df[c] < 0) if c in NEGATIVE_IS_MISSING else (df[c] == -1)
    rows.append({"feature": c, "missing_%": 100 * miss.mean(),
                 "fraud_%_if_missing": 100 * df.loc[miss, TARGET].mean(),
                 "fraud_%_if_present": 100 * df.loc[~miss, TARGET].mean()})
missing = pd.DataFrame(rows).set_index("feature").round(3)
missing["ratio"] = (missing["fraud_%_if_missing"] / missing["fraud_%_if_present"]).round(2)
print("nulls in the raw data:", int(df.isna().sum().sum()))
display(missing)

fig = go.Figure()
fig.add_bar(y=missing.index, x=missing["fraud_%_if_present"], name="value present", orientation="h",
            marker_color="#b8c4d0")
fig.add_bar(y=missing.index, x=missing["fraud_%_if_missing"], name="value missing (sentinel)", orientation="h",
            marker_color=F.BLUE)
fig.update_layout(barmode="group")
fig.update_xaxes(title="Fraud rate (%)")
F.style(fig, "Missingness is informative: keep it as a signal, do not impute it away", height=420)
F.save(fig, "eda_missingness")
fig.show()

# %% [markdown]
# ## 3 · Month-to-month drift (Population Stability Index)
#
# PSI of every feature in month *m* against month 0 (deciles of month 0 as bins for numeric
# features). Rule of thumb (Siddiqi, 2006): < 0.1 stable, 0.1–0.25 moderate, > 0.25 large.

# %%
feats = NUMERIC + BINARY + CATEGORICAL
ref = df[df[MONTH_COL] == 0]
psi = pd.DataFrame({m: {c: psi_between(ref[c], df.loc[df[MONTH_COL] == m, c]) for c in feats}
                    for m in range(1, 8)})
psi = psi.loc[psi.max(axis=1).sort_values(ascending=False).index]
display(psi.round(3).head(12))
print("features with PSI > 0.10 in any month:", int((psi.max(axis=1) > 0.10).sum()),
      "| > 0.25:", int((psi.max(axis=1) > 0.25).sum()))

top = psi.head(12)
fig = go.Figure(go.Heatmap(z=top.values, x=[f"m{m}" for m in top.columns], y=top.index, zmin=0,
                           zmax=max(0.3, float(top.values.max())), colorscale="Blues",
                           colorbar=dict(title="PSI"), text=np.round(top.values, 2), texttemplate="%{text}"))
fig.update_yaxes(autorange="reversed", showgrid=False)
fig.update_xaxes(title="BAF month (vs. month 0)")
F.style(fig, "Real temporal drift: the 12 most-shifting features", height=520, legend_bottom=False)
F.save(fig, "eda_psi_heatmap")
fig.show()

# %% [markdown]
# ## 4 · Univariate signal
#
# Univariate ROC-AUC of each feature on months 0–1 (the training history), reported as
# max(AUC, 1 − AUC) so that direction does not matter; categorical features are scored by
# their category fraud rate.

# %%
hist = df[df[MONTH_COL] <= 1]
auc = {}
for c in feats:
    x = hist[c]
    if c in CATEGORICAL:
        x = x.map(hist.groupby(c)[TARGET].mean())
    a = roc_auc_score(hist[TARGET], x)
    auc[c] = max(a, 1 - a)
auc = pd.Series(auc).sort_values(ascending=False)
display(auc.round(3).head(10).to_frame("univariate AUC"))

fig = go.Figure(go.Bar(x=auc.values[::-1], y=auc.index[::-1], orientation="h", marker_color=F.BLUE))
fig.add_vline(x=0.5, line=dict(color=F.GREY, dash="dot"))
fig.update_xaxes(title="Univariate ROC-AUC (direction-free)", range=[0.45, max(0.8, auc.max() + 0.02)])
F.style(fig, "No single feature separates fraud well: signal is spread over many features", height=720)
F.save(fig, "eda_univariate_auc")
fig.show()

# %%
show = [c for c in auc.index if c not in CATEGORICAL][:6]
fig = go.Figure()
for i, c in enumerate(show):
    x = hist[c]
    q = pd.qcut(x.rank(method="first"), 10, labels=False)
    r = hist.groupby(q)[TARGET].mean() * 100
    fig.add_scatter(x=np.arange(1, 11), y=r.values, name=c, mode="lines+markers",
                    line=dict(color=F.PALETTE[i % 6], width=2.5))
fig.update_xaxes(title="Feature decile (1 = lowest)", dtick=1)
fig.update_yaxes(title="Fraud rate (%)", rangemode="tozero")
F.style(fig, "Fraud rate by decile of the six strongest numeric features", height=480)
F.save(fig, "eda_fraud_by_decile")
fig.show()

# %% [markdown]
# ## 5 · Redundancy and leakage

# %%
num = hist[NUMERIC].replace(-1, np.nan)
corr = num.corr(method="spearman")
pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().abs()
         .sort_values(ascending=False))
display(pairs.head(6).round(3).to_frame("|Spearman ρ|"))
print("max univariate AUC:", round(auc.max(), 3), "(a leaking feature would sit near 1.0)")
print("duplicate rows:", int(hist.duplicated().sum()))
# velocity_4w is a rolling application count: its level moves with the calendar (PSI ~4-6 vs month 0)
v4 = df.groupby(MONTH_COL)["velocity_4w"].median()
print("median velocity_4w by month:", v4.round(0).to_dict())
print("month as a predictor (AUC):", round(roc_auc_score(df[TARGET], df[MONTH_COL]), 3),
      "-> month is never used as a feature; it is only the time axis")

fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale="RdBu",
                           reversescale=True, colorbar=dict(title="ρ")))
fig.update_yaxes(autorange="reversed", showgrid=False)
F.style(fig, "Spearman correlation of numeric features (months 0–1)", width=820, height=760,
        legend_bottom=False)
F.save(fig, "eda_correlation")
fig.show()

# %% [markdown]
# ## 6 · Fairness group
#
# The BAF paper evaluates predictive equality across age (≥ 50 vs < 50). `customer_age` is a
# feature (kept: dropping it would hide, not remove, the dependence) and the fairness group.

# %%
grp = np.where(hist[AGE_COL] >= 50, "≥ 50", "< 50")
display(hist.groupby(grp)[TARGET].agg(share="size", fraud_rate="mean")
        .assign(share=lambda d: (100 * d["share"] / len(hist)).round(1),
                fraud_rate=lambda d: (100 * d["fraud_rate"]).round(3)))

# %% [markdown]
# ## Findings and hypotheses
#
# The findings with numbers are printed above; `docs/results/eda_summary.json` (written below)
# keeps them for the report. They motivate three hypotheses, tested in `02_model_selection`:
#
# * **H1 — model family.** A tree ensemble beats a linear model at the operating point (recall at
#   5 % FPR), because the signal is spread over many weak, non-linear features (section 4) and
#   missingness interacts with them (section 2).
# * **H2 — temporal degradation.** A model trained on months 0–1 and never updated loses
#   performance over months 2–7, because prevalence rises and several features drift (sections 1, 3).
#   This is the case for the MLOps retraining loop.
# * **H3 — fairness.** At a fixed alert budget, the false-positive rate differs between applicants
#   aged ≥ 50 and < 50 (section 6).

# %%
import json  # noqa: E402

summary = {
    "rows": int(len(df)), "months": int(df[MONTH_COL].nunique()),
    "fraud_rate_overall_pct": round(100 * df[TARGET].mean(), 3),
    "fraud_rate_by_month_pct": per_month["fraud_rate_%"].to_dict(),
    "missing_pct": missing["missing_%"].to_dict(),
    "missing_fraud_ratio": missing["ratio"].to_dict(),
    "psi_max_by_feature_top5": psi.max(axis=1).head(5).round(3).to_dict(),
    "n_features_psi_gt_010": int((psi.max(axis=1) > 0.10).sum()),
    "n_features_psi_gt_025": int((psi.max(axis=1) > 0.25).sum()),
    "univariate_auc_top5": auc.head(5).round(3).to_dict(),
    "max_abs_spearman": round(float(pairs.iloc[0]), 3), "max_abs_spearman_pair": list(pairs.index[0]),
    "fraud_rate_by_age_group_pct": (100 * hist.groupby(grp)[TARGET].mean()).round(3).to_dict(),
}
F.FIG_DIR.parent.joinpath("results").mkdir(parents=True, exist_ok=True)
(F.FIG_DIR.parent / "results" / "eda_summary.json").write_text(json.dumps(summary, indent=1))
summary
