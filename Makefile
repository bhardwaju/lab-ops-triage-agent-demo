# Lab Ops Triage Agent - developer tasks.
# Override on the command line, for example: make deploy PROJECT_ID=my-project

PYTHON      ?= python3.12
VENV        ?= .venv
BIN         := $(VENV)/bin
AGENT       := lab_ops_triage_agent
EVAL_DIR    := tests/eval/data

PROJECT_ID  ?=
REGION      ?= us-central1
DISPLAY_NAME ?= lab-ops-triage-agent-demo
IMAGE       ?= lab-ops-triage-agent-demo:local

.DEFAULT_GOAL := help
.PHONY: help venv install install-gcp lint format hygiene test eval check \
        run web adk-run api-server adk-eval tf-fmt tf-validate tf-plan \
        docker-build docker-run deploy clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

venv: ## Create the virtual environment
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip

install: venv ## Install the package with dev dependencies
	$(BIN)/python -m pip install -e ".[dev]"

install-gcp: venv ## Install with dev and optional Google Cloud dependencies
	$(BIN)/python -m pip install -e ".[dev,gcp]"

lint: ## Lint and check formatting with ruff
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: ## Auto-fix lint findings and format
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

hygiene: ## Check for bare print() calls and hardcoded secrets
	$(BIN)/python scripts/ci_checks.py

test: ## Run unit, offline integration and offline eval checks
	$(BIN)/python -m pytest

eval: ## Run golden evals against a live model (needs credentials, costs quota)
	LAB_OPS_RUN_LIVE_EVALS=1 $(BIN)/python -m pytest tests/eval -m live_eval -rs

check: lint hygiene test tf-fmt ## Run everything CI runs, except terraform validate

run: ## Chat with the desk from the terminal (persistent SQLite sessions)
	$(BIN)/python main.py

web: ## Open the ADK developer UI
	$(BIN)/adk web --session_service_uri "sqlite+aiosqlite:///./.data/sessions.db" .

adk-run: ## Chat with the desk using the ADK CLI
	$(BIN)/adk run $(AGENT)

api-server: ## Serve the agent over HTTP with the ADK API server
	$(BIN)/adk api_server --session_service_uri "sqlite+aiosqlite:///./.data/sessions.db" .

adk-eval: ## Run golden evals with the ADK CLI (needs credentials, costs quota)
	$(BIN)/adk eval $(AGENT) $(EVAL_DIR)/incident_triage.test.json \
		$(EVAL_DIR)/refund_triage.test.json \
		--config_file_path $(EVAL_DIR)/test_config.json --print_detailed_results

tf-fmt: ## Check Terraform formatting
	terraform -chdir=terraform fmt -check -recursive

tf-validate: ## Validate the Terraform configuration (downloads providers)
	terraform -chdir=terraform init -backend=false -input=false
	terraform -chdir=terraform validate

tf-plan: ## Show the Terraform plan (requires PROJECT_ID and gcloud auth)
	@test -n "$(PROJECT_ID)" || (echo "Set PROJECT_ID, e.g. make tf-plan PROJECT_ID=my-project" && exit 1)
	terraform -chdir=terraform init -input=false
	terraform -chdir=terraform plan -var "project_id=$(PROJECT_ID)" -var "region=$(REGION)"

docker-build: ## Build the container image
	docker build -t $(IMAGE) .

docker-run: ## Run the container locally on port 8080 (reads .env)
	docker run --rm -p 8080:8080 --env-file .env $(IMAGE)

deploy: ## Deploy to Vertex AI Agent Engine with the ADK CLI
	@test -n "$(PROJECT_ID)" || (echo "Set PROJECT_ID, e.g. make deploy PROJECT_ID=my-project" && exit 1)
	$(BIN)/adk deploy agent_engine --project=$(PROJECT_ID) --region=$(REGION) \
		--display_name="$(DISPLAY_NAME)" --otel_to_cloud $(AGENT)

clean: ## Remove caches and local session data
	rm -rf .pytest_cache .ruff_cache .data build dist *.egg-info
	find . -name __pycache__ -type d -not -path "./$(VENV)/*" -prune -exec rm -rf {} +
