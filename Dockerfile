# Runs the dashboard. Build after running the pipeline (data/outputs must exist).
#   docker build -t demand-forecasting .
#   docker run -p 8501:8501 demand-forecasting
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir streamlit plotly duckdb pandas pyarrow pyyaml numpy
COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY configs ./configs
COPY .streamlit ./.streamlit
COPY data/outputs ./data/outputs
ENV PYTHONPATH=/app/src
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
