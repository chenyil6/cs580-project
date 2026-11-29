# Reproduce everything with `make all` (MySQL must be running for `mysql` and `analysis`).
PYTHON ?= python3
MYSQL_ARGS ?=

.PHONY: help install test lint answers mysql analysis join-buffer figures all clean

help:
	@echo "make install      install the package with all extras (editable)"
	@echo "make test         run the test suite"
	@echo "make lint         check style with ruff"
	@echo "make answers      Problems 1, 4, 5, 7 on the supplied data  -> results/"
	@echo "make mysql        Problem 6 on MySQL                         -> results/p6_*"
	@echo "make analysis     analysis experiments (incl. MySQL)         -> results/analysis/"
	@echo "make join-buffer  MySQL join-buffer spill experiment         -> results/analysis/join_buffer.json"
	@echo "make figures      redraw the figures from results/           -> report/figures/"
	@echo "Pass MySQL credentials with MYSQL_ARGS=\"--password ...\""

install:
	$(PYTHON) -m pip install -e ".[all]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src experiments tests

answers:
	$(PYTHON) experiments/run_experiments.py

mysql:
	$(PYTHON) experiments/run_p6_mysql.py $(MYSQL_ARGS)

analysis:
	$(PYTHON) experiments/run_analysis.py $(MYSQL_ARGS)

join-buffer:
	$(PYTHON) experiments/run_join_buffer.py $(MYSQL_ARGS)

figures:
	$(PYTHON) experiments/make_figures.py

all: test answers mysql analysis join-buffer figures

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
