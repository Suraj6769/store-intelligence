FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Only install API deps (NO torch, ultralytics, opencv)
RUN pip install --no-cache-dir \
    fastapi uvicorn[standard] httpx sqlalchemy[asyncio] aiosqlite \
    pydantic pandas pyyaml rich numpy pytest pytest-asyncio

COPY app/ ./app/
COPY config/ ./config/
COPY data/ ./data/
COPY events/ ./events/

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]