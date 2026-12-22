# Model card: `fraud-detector`

Structure after Mitchell et al. (2019), *Model Cards for Model Reporting*, FAT* '19, 220–229. Numbers come from `docs/results/model_selection.csv` and `docs/results/model_selection.json`, written by `notebooks/02_model_selection.ipynb`.

## Model

| | |
|---|---|
| Type | scikit-learn `HistGradientBoostingClassifier` in a `Pipeline` (sentinel → NaN, ordinal encoding of 5 categorical features, 29 features in total) |
| Hyper-parameters | learning rate 0.03, max leaf nodes 15, min samples per leaf 100, L2 regularisation 3.0, early stopping on a 15 % internal split (max 400 iterations) |
| How they were chosen | randomised search over 20 configurations on an inner temporal split (train BAF month 0, validate month 1); `docs/results/hgb_search.csv` |
| Output | fraud probability in [0, 1] plus a risk band: *high* = riskiest 5 % (the alert budget), *medium* = next 10 %, from score quantiles of the champion's most recent training weeks |
| Serialisation | skops (no pickle code execution); only allow-listed types load |
| Versioning | every retrain is an MLflow run; promoted models are registered as `fraud-detector` with alias `champion`; the API image bakes in one version |

## Intended use

Ranking online applications by fraud risk so reviewers see the riskiest first. **Decision support only**: the model never rejects an application. Not intended for automated denial, credit decisions or any use on real people without a fairness review (see below).

## Training and evaluation data

BAF Base (see `docs/DATA_CARD.md`). Selection: train on months 0–1 (260,060 applications), validate on month 2 (136,979 applications, 1,198 frauds). Production model v1: trained on the committed 25 % subsample of months 0–1; later versions on a rolling 16-week window.

## Model selection (validation month 2, 95 % CIs from 1,000 paired bootstrap resamples)

| Candidate | Recall at 5 % FPR | PR-AUC | ROC-AUC | Brier | FPR ratio ≥50 / <50 | Latency (ms/request) | Difference to best (paired) |
|---|---|---|---|---|---|---|---|
| Prior baseline | 0.050 [0.050, 0.050] | 0.009 [0.008, 0.009] | 0.500 | 0.0087 | 1.00 | 0.0 | −0.479 [−0.506, −0.450] |
| Logistic regression | 0.495 [0.467, 0.524] | 0.115 [0.100, 0.134] | 0.876 | 0.1406 | 3.93 | 2.1 | −0.033 [−0.052, −0.013] |
| Gradient boosting (defaults) | 0.507 [0.477, 0.536] | 0.121 [0.106, 0.140] | 0.881 | 0.0082 | 3.65 | 5.4 | −0.022 [−0.037, −0.007] |
| Random forest | 0.495 [0.465, 0.523] | 0.110 [0.096, 0.127] | 0.873 | 0.0204 | 4.14 | 15.2 | −0.033 [−0.052, −0.012] |
| **Gradient boosting (tuned)** | **0.529 [0.500, 0.556]** | **0.129 [0.112, 0.149]** | **0.885** | **0.0081** | 3.82 | 7.7 | — |

**Rule:** the simplest candidate that is not significantly worse than the best one (paired difference CI contains 0). Every simpler candidate is significantly worse, so the tuned model is selected. The margin over logistic regression is small (≈ 3 points of recall) but consistent: refitting on months 0–2 and testing on month 3 keeps the order (0.564 vs 0.540). The tuned model is also well calibrated (Brier 0.008), while the class-weighted logistic regression is not (0.141).

At the operational alert budget (review the riskiest 5 % of applications), the selected model catches 51.7 % of fraud at 9.0 % precision. Fraud prevalence is 0.9 %, so that precision is ten times the base rate.

## Hypotheses (from `notebooks/01_eda`)

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | A tree ensemble beats a linear model at the operating point | Supported for boosting, not for the random forest | +0.033 [+0.013, +0.052] recall at 5 % FPR, tuned boosting vs logistic regression |
| H2 | A frozen model degrades over the real months 2–7 | **Not supported** | recall at 5 % FPR month 2 0.529 → month 7 0.573 (difference +0.044 [+0.008, +0.081]) |
| H3 | False-positive rates differ by age group | Supported | FPR(age ≥ 50) / FPR(age < 50) = 3.82 [3.67, 4.02] at the 5 % alert budget |

H2 matters for the MLOps design. BAF's real months drift strongly in their inputs (PSI above 1 for the velocity features), yet a frozen model does not lose performance there. Input drift is not the same as performance drift. That is why the retraining loop combines a schedule, an input-drift trigger and a label-based performance trigger, and why releases 7–12 inject the shifts (concept, prior) that do hurt a frozen model.

## Fairness

The model flags applicants aged 50 or over as false positives almost 4× as often as younger applicants. BAF Base is known to carry this bias (Jesus et al., 2022). The pipeline measures the ratio every week once labels arrive (MLflow metric `live_fpr_ratio_age`, figure `reports/fig_fairness.png`). Mitigation, such as group-wise thresholds or constrained training, is not implemented. In a real deployment it would be a precondition for use.

## Limits

* Synthetic data (CTGAN + noise): absolute numbers do not transfer to a real portal.
* Proxy domain: bank-account openings, not benefit applications.
* The probability is calibrated to the training window's prevalence; under prior shift, probabilities drift even when the ranking holds. The risk bands are quantile-based for that reason.
* Labels are assumed complete after one week. Real fraud labels arrive later and are incomplete (undetected fraud stays labelled 0).
