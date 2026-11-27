.PHONY: install ingest ingest-online run test eval eval-real judge-calibrate docker-up smoke

BIN := .venv/bin

install:
	python3 -m venv .venv && $(BIN)/pip install -e ".[dev]"

ingest:
	$(BIN)/python -m app.rag.ingest

ingest-online:
	INGEST_ONLINE=1 $(BIN)/python -m app.rag.ingest

run:
	$(BIN)/uvicorn app.main:app --reload --port 8000

test:
	$(BIN)/pytest -q

eval:
	$(BIN)/pytest -q tests/evals

# Real-model eval (needs ANTHROPIC_API_KEY; costs API calls): golden + held-out, 3 repeats, LLM judge.
eval-real:
	$(BIN)/python -m app.evaluation --real --repeats 3 --judge --set all

# Judge vs human labels (Cohen's kappa >= 0.6 to accept the judge as a gate).
judge-calibrate:
	$(BIN)/python -m app.evals.calibrate

docker-up:
	docker compose up --build

smoke:
	./scripts/smoke.sh
