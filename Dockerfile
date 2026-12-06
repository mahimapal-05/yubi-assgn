FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install pinned dependencies first for deterministic layer caching
COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir --require-hashes=false -r requirements.lock

COPY src ./src
COPY tests ./tests
COPY data ./data
COPY run.py README.md SUBMISSION.md ./

RUN pip install --no-cache-dir --no-deps -e .

CMD ["python", "run.py"]
