FROM python:3.12-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /uvx /usr/local/bin/

# Install dependencies first for layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application code and data
COPY src/ src/
COPY data/ data/
COPY chainlit.md ./
COPY .chainlit/ .chainlit/
COPY README.md ./

# Install the project itself (dependencies are already cached above)
RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "chainlit", "run", "src/app.py", "--host", "0.0.0.0", "--port", "8000"]
