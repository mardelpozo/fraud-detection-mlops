"""Ingest the Bank Account Fraud (BAF) Base dataset from Kaggle, reproducibly.

  python -m fraudmlops.ingest          # or: make data

1. Downloads Base.csv through the Kaggle API, pinned to one dataset version,
   unless data/raw/Base.csv already exists (a hand download works too).
   Credentials come from KAGGLE_API_TOKEN / KAGGLE_USERNAME+KAGGLE_KEY or
   ~/.kaggle/kaggle.json and are never printed.
2. Verifies its SHA-256 against data/manifest.json (committed), so everyone
   trains on byte-identical data.
3. Validates it against the data contract (contract.py).
4. Writes typed parquet (data/raw/base.parquet) and updates the manifest with
   provenance, licence, row counts and fraud rate per month.
Re-running is idempotent: nothing happens if the parquet matches the manifest.

data/raw/ is git-ignored: the raw file is never redistributed by this repo.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone

import pandas as pd

from . import contract
from .config import DROPPED, MONTH_COL, PATHS, TARGET

KAGGLE_DATASET = "sgpjesus/bank-account-fraud-dataset-neurips-2022"
KAGGLE_VERSION = 2          # pinned: version 2 is the current release (Base.csv, 213,427,735 bytes)
FILE = "Base.csv"
SOURCE = {
    "name": "Bank Account Fraud Dataset Suite (NeurIPS 2022), Base variant",
    "url": f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}/versions/{KAGGLE_VERSION}",
    "kaggle_dataset": KAGGLE_DATASET,
    "kaggle_version": KAGGLE_VERSION,
    "file": FILE,
    "licence": "CC BY-NC-SA 4.0",
    "citation": "Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R. P., Gama, J., & Bizarro, P. "
                "(2022). Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation. "
                "NeurIPS 2022 Datasets and Benchmarks. arXiv:2211.13358",
}

RAW_CSV = PATHS.raw / FILE
RAW_PARQUET = PATHS.raw / "base.parquet"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    return json.loads(PATHS.manifest.read_text()) if PATHS.manifest.exists() else {}


def save_manifest(m: dict) -> None:
    PATHS.manifest.parent.mkdir(parents=True, exist_ok=True)
    PATHS.manifest.write_text(json.dumps(m, indent=1) + "\n")


def download() -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi  # imported lazily: CI never needs it

    api = KaggleApi()
    api.authenticate()
    PATHS.raw.mkdir(parents=True, exist_ok=True)
    api.dataset_download_file(f"{KAGGLE_DATASET}/{KAGGLE_VERSION}", FILE, path=str(PATHS.raw), quiet=True)
    z = PATHS.raw / f"{FILE}.zip"
    if z.exists():
        with zipfile.ZipFile(z) as zf:
            zf.extract(FILE, PATHS.raw)
        z.unlink()


def ingest(force: bool = False) -> dict:
    m = load_manifest()
    raw = m.get("raw", {})
    if not force and RAW_PARQUET.exists() and raw.get("parquet_sha256") == sha256(RAW_PARQUET):
        print(f"{RAW_PARQUET.relative_to(PATHS.root)} matches the manifest: nothing to do")
        return m
    if not RAW_CSV.exists():
        print(f"downloading {FILE} (Kaggle {KAGGLE_DATASET}, version {KAGGLE_VERSION}) ...")
        download()
    digest = sha256(RAW_CSV)
    expected = raw.get("csv_sha256")
    if expected and digest != expected:
        sys.exit(f"checksum mismatch for {FILE}: got {digest}, manifest says {expected}. "
                 "Delete data/raw/ and re-run, or check the pinned Kaggle version.")

    df = pd.read_csv(RAW_CSV)
    errors = contract.validate(df.assign(application_id=[f"raw-{i}" for i in range(len(df))]), labelled=True)
    if errors:
        sys.exit("raw data breaks the data contract:\n  " + "\n  ".join(errors))
    for c in DROPPED:
        if df[c].nunique() > 1:
            sys.exit(f"{c} is expected to be constant in the Base variant but is not")
    df = df.drop(columns=DROPPED)
    df.to_parquet(RAW_PARQUET, index=False)

    per_month = df.groupby(MONTH_COL)[TARGET].agg(["size", "mean"])
    m["source"] = SOURCE
    m["raw"] = {
        "csv_sha256": digest,
        "csv_bytes": RAW_CSV.stat().st_size,
        "parquet_sha256": sha256(RAW_PARQUET),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "dropped_columns": DROPPED,
        "per_month": {int(k): {"rows": int(r["size"]), "fraud_rate": round(float(r["mean"]), 5)}
                      for k, r in per_month.iterrows()},
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_manifest(m)
    print(f"ingested {len(df):,} rows, {per_month.shape[0]} months; "
          f"manifest -> {PATHS.manifest.relative_to(PATHS.root)}")
    return m


def load_base() -> pd.DataFrame:
    """The typed BAF Base table (run `make data` first)."""
    if not RAW_PARQUET.exists():
        sys.exit(f"{RAW_PARQUET} not found: run `make data` (python -m fraudmlops.ingest) first")
    return pd.read_parquet(RAW_PARQUET)


if __name__ == "__main__":
    ingest(force="--force" in sys.argv)
