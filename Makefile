.PHONY: setup lint test train eval serve

PYTHON := uv run python

setup:
	uv sync --extra dev

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

train:
	$(PYTHON) -m tbxray.models.train --config configs/train_default.yaml

eval:
	$(PYTHON) -m tbxray.eval.cross_dataset --config configs/eval_default.yaml

serve:
	uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000
