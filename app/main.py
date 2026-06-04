"""FastAPI entrypoint with all routes."""
import time
import uuid
import json
from datetime import datetime, timezone
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from .database import get_db, async_engine
from .models import (
    IngestRequest, IngestResponse, MetricsResponse, FunnelResponse,
    HeatmapResponse, AnomaliesResponse, HealthResponse
)
from .ingestion import ingest_events
from .metrics import compute_metrics
from .funnel import compute_funnel
from .heatmap import compute_heatmap
from .anomalies import detect_anomalies
from .health import check_health
from .pos_loader import load_pos_csv

_start_time = datetime.now(timezone.utc)

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await async_engine.dispose()

app = FastAPI(title="Store Intelligence API", version="1.0.0", lifespan=lifespan)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    trace_id = str(uuid.uuid4())[:8]
    request.state.trace_id = trace_id
    start = time.time()
    response = await call_next(request)
    latency = (time.time() - start) * 1000
    print(json.dumps({
        "trace_id": trace_id,
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "latency_ms": round(latency, 2),
        "store_id": request.path_params.get("id") or request.query_params.get("store_id")
    }))
    response.headers["X-Trace-Id"] = trace_id
    return response

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Service temporarily unavailable", "type": type(exc).__name__}
    )

@app.post("/events/ingest", response_model=IngestResponse)
async def events_ingest(request: Request, payload: IngestRequest, db: AsyncSession = Depends(get_db)):
    if len(payload.events) > 500:
        raise HTTPException(status_code=400, detail="Batch size exceeds 500")
    result = await ingest_events(db, payload.events)
    print(json.dumps({
        "trace_id": getattr(request.state, "trace_id", "no-trace"),
        "endpoint": "/events/ingest",
        "event_count": len(payload.events),
        "ingested": result.ingested,
        "status_code": 200
    }))
    return result

@app.get("/stores/{store_id}/metrics", response_model=MetricsResponse)
async def store_metrics(store_id: str, db: AsyncSession = Depends(get_db)):
    return await compute_metrics(db, store_id)

@app.get("/stores/{store_id}/funnel", response_model=FunnelResponse)
async def store_funnel(store_id: str, window_hours: Optional[int] = 2160, db: AsyncSession = Depends(get_db)):
    return await compute_funnel(db, store_id, window_hours)

@app.get("/stores/{store_id}/heatmap", response_model=HeatmapResponse)
async def store_heatmap(store_id: str, window_hours: Optional[int] = 2160, db: AsyncSession = Depends(get_db)):
    return await compute_heatmap(db, store_id, window_hours)

@app.get("/stores/{store_id}/anomalies", response_model=AnomaliesResponse)
async def store_anomalies(store_id: str, db: AsyncSession = Depends(get_db)):
    return await detect_anomalies(db, store_id)

@app.get("/health", response_model=HealthResponse)
async def health(db: AsyncSession = Depends(get_db)):
    return await check_health(db, _start_time)

@app.post("/admin/load-pos/{store_id}")
async def admin_load_pos(store_id: str, csv_path: str, db: AsyncSession = Depends(get_db)):
    try:
        result = await load_pos_csv(db, csv_path, store_id)
        return result
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"CSV file not found: {csv_path}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"POS load failed: {str(exc)}")