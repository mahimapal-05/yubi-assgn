.PHONY: run test bench docker-build docker-run

PYTHON ?= python

run:
	$(PYTHON) run.py

test:
	$(PYTHON) -m pytest tests/

bench:
	$(PYTHON) run.py --bench-only

docker-build:
	docker build -t yubi-bond-engine:latest .

docker-run:
	docker run --rm yubi-bond-engine:latest
