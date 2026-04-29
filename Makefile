# EDA Report Generator — Makefile
# ================================

SHELL := /bin/bash
.PHONY: install test run run-zh clean help

help:
	@echo "Usage:"
	@echo "  make install    Install dependencies"
	@echo "  make test       Run all tests"
	@echo "  make run        Run full pipeline (English, default)"
	@echo "  make run-zh     Run full pipeline (Chinese)"
	@echo "  make clean      Remove generated output and cache files"
	@echo "  make data       Regenerate sample dataset"

install:
	pip install -r requirements.txt

test:
	python3 -m pytest tests/ -v --tb=short

run:
	python3 run_pipeline.py --lang en --title "Employee Survey EDA Report"

run-zh:
	python3 run_pipeline.py --lang zh --title "员工调查 EDA 报告"

data:
	python3 sample_data/generate_data.py

clean:
	rm -rf eda_output/ output/ demo-output/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name '*.pyc' -delete
