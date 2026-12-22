# Data card

Structure after Gebru et al. (2021), *Datasheets for Datasets*, Communications of the ACM 64(12), 86–92. Numbers come from `data/manifest.json` and `docs/results/eda_summary.json`.

## Source

| | |
|---|---|
| Dataset | Bank Account Fraud (BAF) Dataset Suite, **Base** variant (Jesus et al., 2022, NeurIPS Datasets & Benchmarks, arXiv:2211.13358) |
| Publisher | Feedzai, via Kaggle `sgpjesus/bank-account-fraud-dataset-neurips-2022`, **version 2** (pinned in `src/fraudmlops/ingest.py`) |
| File | `Base.csv`, 213,427,735 bytes, SHA-256 `7bf10a37…f9b809` (full hash in `data/manifest.json`) |
| Licence | CC BY-NC-SA 4.0. Code in this repository: MIT. Derived data committed here: CC BY-NC-SA 4.0, see `data/LICENSE` |
| Size | 1,000,000 bank-account opening applications, 8 months (0–7), 30 features + label |
| Label | `fraud_bool` (1 = fraudulent application), 1.10 % overall, 0.88–1.48 % by month |

## How it was made

BAF is **synthetic tabular data**: a CTGAN was trained on a real, anonymised Feedzai bank-account-opening dataset, sampled, and noise was added for privacy (Jesus et al., 2022). The generator was designed to keep the real data's imbalance, temporal drift and group biases, which is why the suite is used as a fraud and fairness benchmark. It contains no real person.

## Why this dataset fits the task

The task describes online applications for money with a fraud label. BAF is the closest open, licensed, realistic equivalent: online applications, identity, contact, device and velocity signals, delayed fraud labels and real month-to-month drift. **It is a proxy**: these are bank-account applications, not benefit applications. The pipeline uses only the schema, so a real benefit portal would only need a new schema and contract.

## Preprocessing (`make data`, `src/fraudmlops/ingest.py`)

1. Download pinned version 2 through the Kaggle API (or use a hand-downloaded `data/raw/Base.csv`).
2. Verify the SHA-256 against `data/manifest.json`.
3. Validate the data contract (`src/fraudmlops/contract.py`, pandera): types, ranges, allowed categories, binary flags, label in {0, 1}, no nulls.
4. Drop `device_fraud_count`, which is constant (0) in the Base variant.
5. Write typed parquet (`data/raw/base.parquet`, git-ignored) and the manifest (provenance, licence, rows and fraud rate per month).

**Missing values** are sentinels, not nulls: `-1` in `prev_address_months_count` (71.3 % missing), `bank_months_count` (25.4 %), `current_address_months_count` (0.4 %), `session_length_in_minutes` (0.2 %), `device_distinct_emails_8w` (0.04 %), and any negative `intended_balcon_amount` (74.3 %). Missingness is informative: fraud is 4.6× more frequent when `prev_address_months_count` is missing. The models turn sentinels into NaN inside their own pipelines, so training and serving handle them identically.

## The simulated year (`src/fraudmlops/baf.py`)

| Period | Weeks | Content |
|---|---|---|
| History | −8 … −1 | BAF months 0–1, labelled; trains model v1 |
| Releases 1–6 | 0 … 23 | BAF months 2–7 unchanged: **real temporal drift** |
| Releases 7–12 | 24 … 47 | bootstrap of month 7 + **one controlled shift each** (cumulative) |

* **Subsample.** Each month is subsampled uniformly at random to 25 % (seed 42). This keeps the committed data small (≈ 20 MB) and the yearly simulation fast. Model selection uses the full months.
* **Weeks.** BAF has no timestamp below the month, so each month is split into four weekly batches by a seeded shuffle. Within-month order is therefore random by construction.
* **Label delay.** Labels arrive one week after the application (`data/incoming/outcomes/`).
* **Injected shifts** (`src/fraudmlops/drift_injection.py`, taxonomy of Moreno-Torres et al., 2012, and Gama et al., 2014). Each changes only the intended distribution:

| Release | Shift | Implementation | What it tests |
|---|---|---|---|
| 7 | Covariate shift | importance resampling towards lower `income` and `credit_risk_score` (exponential tilt 0.6 per SD); P(y\|x) unchanged | the PSI drift trigger |
| 9 | Emerging category | 20 % of applications get an unseen `device_os = "app"` | unseen-category handling (contract tolerance, encoder) and the drift trigger |
| 10 | Concept shift | in the segment `housing_status = BC` and `payment_type = AA` (previously low risk), legitimate applications are relabelled until the segment's fraud rate is 8 %; inputs unchanged | the performance trigger: invisible to input PSI |
| 12 | Prior shift | fraud prevalence × 1.5 by class-conditional resampling; P(x\|y) unchanged | the score-distribution and performance monitors |

Releases 8 and 11 add nothing new, which shows whether the loop recovers after a shift. To model a covariate shift we resample real rows rather than rescale values: rescaling would change P(y|x) as well, which would be a concept shift in disguise.

## Integrity of committed data

Every committed file (`data/history/history.parquet`, every weekly batch and outcome file) has a SHA-256 in `data/manifest.json`. The pipeline checks the checksum and the data contract before it scores a batch. A batch that fails is moved to `data/quarantine/` with its reasons and is never scored or used for training.

## Known biases and limits

* **Protected attributes.** BAF was built for fairness evaluation: `customer_age`, `income` and `employment_status` are protected attributes in the BAF paper. Here fraud is 0.76 % for applicants under 50 and 2.22 % for 50 and over (months 0–1). `customer_age` stays a feature, and the false-positive-rate ratio by age group (≥ 50 vs < 50) is monitored every week.
* **Synthetic data.** The data is CTGAN output plus noise. Absolute metric values do not transfer to a real portal; relative comparisons (models, policies) are the point.
* **Calendar-driven features.** The velocity features (`velocity_6h`, `velocity_24h`, `velocity_4w`) and `zip_count_4w` are rolling counts. Their level moves with the calendar (PSI up to 6.2 against month 0), so they dominate input-drift alarms.
* **Injected shifts are designed, not observed.** They are labelled as such everywhere and are used only to exercise the retraining triggers.
