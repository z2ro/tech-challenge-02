POETRY ?= poetry
DVC_ENV ?= DVC_SITE_CACHE_DIR=/tmp/dvc-site-cache TMPDIR=/tmp XDG_CACHE_HOME=/tmp

.PHONY: install download preprocess train register registry-status evaluate pipeline test lint format typecheck quality mlflow docker-build docker-up docker-down clean

install:
	$(POETRY) install

download:
	$(POETRY) run purchase-propensity download

preprocess:
	$(POETRY) run purchase-propensity preprocess

train:
	$(POETRY) run purchase-propensity train

register:
	$(POETRY) run purchase-propensity train --register

registry-status:
	$(POETRY) run purchase-propensity registry-status

evaluate:
	$(POETRY) run purchase-propensity evaluate

pipeline:
	$(POETRY) run purchase-propensity pipeline

test:
	$(POETRY) run pytest --cov=src --cov-report=term-missing

lint:
	$(POETRY) run ruff check .

format:
	$(POETRY) run ruff format .

typecheck:
	$(POETRY) run mypy src

quality: lint typecheck test
	$(POETRY) run ruff format --check .

mlflow:
	$(POETRY) run mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db --serve-artifacts --artifacts-destination ./mlartifacts

docker-build:
	docker compose build

docker-up:
	docker compose up

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
