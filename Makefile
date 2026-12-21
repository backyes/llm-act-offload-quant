.PHONY: test test-unit test-integration lint format bench check clean

PYTHON ?= python3
PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) pytest -v tests

test-unit:
	PYTHONPATH=$(PYTHONPATH) pytest -v tests/unit

test-integration:
	PYTHONPATH=$(PYTHONPATH) pytest -v tests/integration

lint:
	ruff check src tests scripts

format:
	ruff check --fix src tests scripts

bench:
	$(PYTHON) scripts/generate_frontier_benchmarks.py

check: lint test

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage dist build *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
