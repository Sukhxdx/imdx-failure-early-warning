PYTHON ?= python

.PHONY: help run predict test drift-weeks serve docker-build docker-run

help:
	@echo "make run                         retrain from data/train.csv"
	@echo "make predict INPUT=... OUTPUT=...  score a future file"
	@echo "make test                        run the unit tests"
	@echo "make drift-weeks                 PSI on the May-June weeks"
	@echo "make serve                       API on PORT (default 8000)"
	@echo "make docker-build                build the image"
	@echo "make docker-run                  run the image on port 8000"

run:
	$(PYTHON) -m imdx.train

INPUT ?= future.csv
OUTPUT ?= pred.csv

predict:
	$(PYTHON) -m imdx.predict_cli --input $(INPUT) --output $(OUTPUT)

test:
	$(PYTHON) -m pytest -q

drift-weeks:
	$(PYTHON) drift_report.py --weeks

serve:
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port $${PORT:-8000}

docker-build:
	docker build -t imdx-failwarn .

docker-run:
	docker run --rm -p 8000:$${PORT:-8000} -e PORT=$${PORT:-8000} imdx-failwarn
