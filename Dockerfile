FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.6.15 /uv /uvx /bin/
WORKDIR /app

COPY pyproject.toml ./
COPY src/ src/
COPY models/ models/

RUN uv sync --no-dev

ENV PATH="/app/.venv/bin:$PATH"
ENV MODEL_PATH="/app/models/model.json"
EXPOSE 8000 8501

CMD ["uvicorn", "mlops_final.api:app", "--host", "0.0.0.0", "--port", "8000"]
