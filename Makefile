.PHONY: setup sample data spark train all app test lint mlflow

setup:            ## create env and install (uv is fast; pip also works)
	uv venv && uv pip install -r requirements.txt && uv pip install -e .

sample:           ## small fake dataset in M5 format (for testing)
	python scripts/make_sample_data.py --items-per-dept 8

data:             ## download the real M5 data (needs a free Kaggle token)
	bash scripts/download_m5.sh

spark:            ## PySpark prep + features
	python -m forecasting.pipeline --stage spark

train:            ## backtest + final model + forecast
	python -m forecasting.pipeline --stage train

all:
	python -m forecasting.pipeline --stage all

app:
	streamlit run app/streamlit_app.py

mlflow:           ## open the experiment tracker at http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db

test:
	pytest -q

lint:
	ruff check src app tests scripts
