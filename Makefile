.PHONY: install train forecast compare mlflow-ui api full test clean lint help docker-build docker-train docker-forecast docker-api docker-up docker-down

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

# ── Local ──

install: ## Install dependencies
	pip install -r requirements.txt

train: ## Train XGBoost model (phases 1-6)
	python main.py train

forecast: ## Generate 48h forecast (phase 7)
	python main.py forecast

compare: ## Compare top MLflow training runs
	python main.py compare

mlflow-ui: ## Launch MLflow UI at http://localhost:5000
	mlflow ui --backend-store-uri mlruns

api: ## Start REST API locally at http://localhost:8000
	uvicorn src.voltix.api:app --host 0.0.0.0 --port 8000 --reload

full: ## Run complete pipeline (train + forecast)
	python main.py full

test: ## Run test suite
	python -m pytest tests/ -v

lint: ## Run linter
	ruff check src/ main.py

clean: ## Remove generated artifacts
	rm -rf forecasts/*.csv forecasts/*.png models/*.joblib plots/

# ── Docker ──

docker-build: ## Build Docker image
	docker build -t voltix:latest .

docker-train: ## Run training in Docker container
	docker compose --profile train up --build train

docker-forecast: ## Run forecast in Docker container
	docker compose --profile forecast up --build forecast

docker-api: ## Start REST API in Docker
	docker compose up -d api

docker-up: ## Start MLflow + API (background)
	docker compose up -d mlflow api

docker-down: ## Stop all Docker services
	docker compose down
