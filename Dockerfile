FROM python:3.13.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install strictly pinned dependencies without cache for deterministic builds
COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir --no-deps -r requirements.lock

# Copy source code, sample evaluation datasets, and test suite
COPY src/ ./src/
COPY data/ ./data/
COPY tests/ ./tests/
COPY scripts/ ./scripts/
COPY README.md SUBMISSION.md ./

# Verify full test suite passes during image verification or run on startup
CMD ["python", "-m", "yubi_bond_engine", "run"]
