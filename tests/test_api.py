# PROMPT: "Write FastAPI pytest tests for store intelligence API covering event ingestion idempotency, metrics computation with zero visitors, and funnel accuracy with re-entry deduplication."
# CHANGES MADE: Added pytest-asyncio config, fixed datetime deprecation, added explicit idempotency test.
# CHANGES MADE: Added DB cleanup fixture and fixed httpx ASGITransport deprecation.

import pytest
import pytest_asyncio
from datetime import datetime, timezone, timedelta
from httpx import AsyncClient, ASGITransport
from sqlalchemy import delete
from unittest.mock import patch

from app.main import app
from app.database import async_session, EventRecord, VisitorSessionRecord, POSTransactionRecord, AnomalyRecord


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest_asyncio.fixture
async def client():
    async with async_session() as session:
        await session.execute(delete(EventRecord))
        await session.execute(delete(VisitorSessionRecord))
        await session.execute(delete(POSTransactionRecord))
        await session.execute(delete(AnomalyRecord))
        await session.commit()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


class TestIngest:
    @pytest.mark.asyncio
    async def test_ingest_batch(self, client):
        events = [
            {
                "event_id": "evt-001",
                "store_id": "STORE_T1",
                "camera_id": "CAM_1",
                "visitor_id": "VIS_a",
                "event_type": "ENTRY",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "zone_id": None,
                "dwell_ms": 0,
                "is_staff": False,
                "confidence": 0.95,
                "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1}
            }
        ]
        r = await client.post("/events/ingest", json={"events": events})
        assert r.status_code == 200
        assert r.json()["ingested"] == 1

    @pytest.mark.asyncio
    async def test_idempotency(self, client):
        ts = datetime.now(timezone.utc).isoformat()
        events = [
            {
                "event_id": "evt-dup-001",
                "store_id": "STORE_T1",
                "camera_id": "CAM_1",
                "visitor_id": "VIS_b",
                "event_type": "ENTRY",
                "timestamp": ts,
                "zone_id": None,
                "dwell_ms": 0,
                "is_staff": False,
                "confidence": 0.9,
                "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1}
            }
        ]
        r1 = await client.post("/events/ingest", json={"events": events})
        r2 = await client.post("/events/ingest", json={"events": events})
        assert r1.json()["ingested"] == 1
        assert r2.json()["duplicates"] == 1
        assert r2.json()["ingested"] == 0

    @pytest.mark.asyncio
    async def test_ingest_batch_too_large(self, client):
        events = [
            {
                "event_id": f"evt-{i}",
                "store_id": "S1",
                "camera_id": "C1",
                "visitor_id": "V1",
                "event_type": "ENTRY",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "zone_id": None,
                "dwell_ms": 0,
                "is_staff": False,
                "confidence": 0.9,
                "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1}
            }
            for i in range(501)
        ]
        r = await client.post("/events/ingest", json={"events": events})
        assert r.status_code == 422


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_returns_200(self, client):
        r = await client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "healthy"
        assert "uptime_seconds" in data

    @pytest.mark.asyncio
    async def test_health_stores_list(self, client):
        r = await client.get("/health")
        assert r.status_code == 200


class TestAdminPOS:
    @pytest.mark.asyncio
    async def test_load_pos_missing_file(self, client):
        r = await client.post("/admin/load-pos/STORE_T1?csv_path=nonexistent.csv")
        assert r.status_code == 404

    @pytest.mark.asyncio
    async def test_load_pos_success(self, client):
        with patch("app.main.load_pos_csv", return_value={"status": "loaded", "inserted": 5}):
            r = await client.post("/admin/load-pos/STORE_T1?csv_path=data/test.csv")
            assert r.status_code == 200
            assert r.json()["inserted"] == 5


class TestMetrics:
    @pytest.mark.asyncio
    async def test_zero_visitors(self, client):
        r = await client.get("/stores/STORE_EMPTY/metrics")
        assert r.status_code == 200
        data = r.json()
        assert data["unique_visitors"] == 0
        assert data["conversion_rate"] == 0.0


class TestFunnel:
    @pytest.mark.asyncio
    async def test_reentry_not_double_counted(self, client):
        ts = datetime.now(timezone.utc)
        base = {
            "store_id": "STORE_T2", "camera_id": "CAM_1", "visitor_id": "VIS_rc",
            "zone_id": None, "dwell_ms": 0, "is_staff": False, "confidence": 0.9,
            "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1}
        }
        events = [
            {**base, "event_id": "fr-1", "event_type": "ENTRY", "timestamp": (ts - timedelta(minutes=10)).isoformat()},
            {**base, "event_id": "fr-2", "event_type": "EXIT", "timestamp": (ts - timedelta(minutes=9)).isoformat(), "session_seq": 2},
            {**base, "event_id": "fr-3", "event_type": "REENTRY", "timestamp": (ts - timedelta(minutes=5)).isoformat(), "session_seq": 3},
            {**base, "event_id": "fr-4", "event_type": "ZONE_ENTER", "timestamp": (ts - timedelta(minutes=4)).isoformat(), "zone_id": "MAKEUP", "session_seq": 4},
        ]
        await client.post("/events/ingest", json={"events": events})
        r = await client.get("/stores/STORE_T2/funnel")
        data = r.json()
        entry_stage = next(s for s in data["stages"] if s["stage"] == "Entry")
        assert entry_stage["count"] == 1


class TestMoreEndpoints:
    @pytest.mark.asyncio
    async def test_funnel_returns_stages(self, client):
        r = await client.get("/stores/STORE_T1/funnel")
        assert r.status_code == 200
        data = r.json()
        assert "stages" in data
        assert any(s["stage"] == "Entry" for s in data["stages"])

    @pytest.mark.asyncio
    async def test_heatmap_returns_cells(self, client):
        r = await client.get("/stores/STORE_T1/heatmap")
        assert r.status_code == 200
        data = r.json()
        assert "cells" in data

    @pytest.mark.asyncio
    async def test_anomalies_returns_list(self, client):
        r = await client.get("/stores/STORE_T1/anomalies")
        assert r.status_code == 200
        data = r.json()
        assert "anomalies" in data

    @pytest.mark.asyncio
    async def test_global_exception_handler(self, client):
        from app.main import global_exception_handler
        from fastapi import Request
        import json
        from unittest.mock import MagicMock

        req = MagicMock(spec=Request)
        response = await global_exception_handler(req, RuntimeError("boom"))
        assert response.status_code == 503
        body = json.loads(response.body)
        assert "unavailable" in body["detail"].lower()