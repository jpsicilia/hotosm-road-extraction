# install, lint and test are the commands CI runs. Uses .venv when it exists, otherwise the active Python.
CONFIG ?= configs/sub_k.yaml configs/sub_i.yaml
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)

.PHONY: install lint format test test-one submission
install:
	$(PYTHON) -m pip install -e ".[dev]"
lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .
test:
	$(PYTHON) -m pytest -rs
test-one:
	$(PYTHON) -m pytest $(TEST)
submission:
	set -e; for c in $(CONFIG); do $(PYTHON) scripts/reproduce_submission.py --config $$c; done
