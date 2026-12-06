.PHONY: run test bench ui verify docker-build docker-run

PYTHON ?= python
PYTHONPATH := src

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m yubi_bond_engine run

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m yubi_bond_engine bench --count 50000

ui:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m yubi_bond_engine ui --port 8000

verify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/verify_submission.py

docker-build:
	docker build -t yubi-bond-engine:1.0.0 .

docker-run:
	docker run --rm yubi-bond-engine:1.0.0
