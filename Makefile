# One entry point per step of the model lifecycle. `make help` lists them.
PY      ?= .venv/bin/python
export PYTHONPATH := src
NB      = .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200

.PHONY: help setup data eda select simulate experiment test lint docker deploy

help:  ## list targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-11s %s\n", $$1, $$2}'

setup:  ## create .venv (Python 3.12) and install pinned dependencies
	python3.12 -m venv .venv
	.venv/bin/pip install -q --upgrade pip
	.venv/bin/pip install -q -r requirements.txt -r requirements-dev.txt

data:  ## download BAF Base (Kaggle, pinned version), verify sha256, validate contract, write parquet
	$(PY) -m fraudmlops.ingest

eda: data  ## execute notebooks/01_eda (figures -> docs/figures)
	.venv/bin/jupytext --to ipynb --update notebooks/01_eda.py -o notebooks/01_eda.ipynb
	cd notebooks && PYTHONPATH=../src $(NB) 01_eda.ipynb

select: data  ## execute notebooks/02_model_selection (writes src/fraudmlops/selected_model.json)
	.venv/bin/jupytext --to ipynb --update notebooks/02_model_selection.py -o notebooks/02_model_selection.ipynb
	cd notebooks && PYTHONPATH=../src $(NB) 02_model_selection.ipynb

simulate: data  ## replay the whole year locally: releases, pipeline, live API checked over REST monthly
	$(PY) -m fraudmlops.simulate

experiment: data  ## retraining-policy experiment, 5 policies x 5 seeds (docs/results)
	$(PY) -m fraudmlops.experiment --seeds 5

test:  ## unit, contract, API and end-to-end tests + infrastructure tests
	.venv/bin/pytest -q
	.venv/bin/pytest -q infra/tests

lint:  ## ruff
	.venv/bin/ruff check src tests scripts infra

docker:  ## build the API image (needs state/champion: run `make simulate` or the pipeline first)
	docker build -t fraud-api:local .

deploy:  ## deploy to AWS with the CDK (see README "Deploy to AWS")
	cd infra && cdk deploy FraudApi
