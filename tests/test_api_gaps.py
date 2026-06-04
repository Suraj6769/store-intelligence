# PROMPT: "Write tests for coverage gaps in main.py, health.py, metrics.py, and heatmap.py."
# CHANGES MADE: Fixed patch paths, added self to class methods, fixed datetime expectations.

import pytest
import pytest_asyncio
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch, AsyncMock
from httpx import AsyncClient, ASGITransport
from app.main import app


@pytest_asyncio.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


class TestMainGaps:
    @pytest.mark.asyncio
    async def test_funnel_endpoint(self, client):
        r = await client.get("/stores/STORE_T1/funnel")
        assert r.status_code == 200
        assert "stages" in r.json()

    @pytest.mark.asyncio
    async def test_heatmap_endpoint(self, client):
        r = await client.get("/stores/STORE_T1/heatmap")
        assert r.status_code == 200
        assert "cells" in r.json()

    @pytest.mark.asyncio
    async def test_anomalies_endpoint(self, client):
        r = await client.get("/stores/STORE_T1/anomalies")
        assert r.status_code == 200
        assert "anomalies" in r.json()

    @pytest.mark.asyncio
    async def test_pos_generic_exception(self, client):
        with patch("app.main.load_pos_csv", side_effect=RuntimeError("db error")):
            r = await client.post("/admin/load-pos/STORE_T1?csv_path=data.csv")
            assert r.status_code == 500


class TestHealthNaiveDatetime:
    @pytest.mark.asyncio
    async def test_health_naive_start_time(self):
        from app.health import check_health
        mock_db = AsyncMock()
        naive = datetime(2026, 1, 1)
        exec_mock = MagicMock()
        exec_mock.all.return_value = []
        mock_db.execute.return_value = exec_mock
        result = await check_health(mock_db, naive)
        assert result.uptime_seconds > 0

    @pytest.mark.asyncio
    async def test_health_naive_last_ts_recent(self):
        from app.health import check_health
        mock_db = AsyncMock()
        now = datetime.now(timezone.utc)
        exec_mock = MagicMock()
        exec_mock.all.return_value = [("STORE_T1",)]
        exec2 = MagicMock()
        exec2.scalar.return_value = datetime.now()
        mock_db.execute.side_effect = [exec_mock, exec2]
        result = await check_health(mock_db, now)
        assert result.stores[0].status == "HEALTHY"


class TestMetricsZoneNone:
    @pytest.mark.asyncio
    async def test_metrics_skips_none_zone(self):
        from app.metrics import compute_metrics

        def _s(v):
            m = MagicMock()
            m.scalar.return_value = v
            return m

        def _a(rows):
            m = MagicMock()
            m.all.return_value = rows
            return m

        def _o(v):
            m = MagicMock()
            m.one_or_none.return_value = v
            return m

        mock_db = AsyncMock()
        mock_db.execute.side_effect = [
            _s(5), _s(2),
            _a([(None, 1000.0), ("MAKEUP", 5000.0)]),
            _s(None),
            _s(0),
            _o((3, 1500.0)),
        ]

        result = await compute_metrics(mock_db, "STORE_T1")
        assert "MAKEUP" in result.avg_dwell_ms
        assert None not in result.avg_dwell_ms
        assert result.queue_depth == 0


class TestHeatmapZoneNone:
    @pytest.mark.asyncio
    async def test_heatmap_skips_none_zone(self):
        from app.heatmap import compute_heatmap

        def _a(rows):
            m = MagicMock()
            m.all.return_value = rows
            return m

        def _s(v):
            m = MagicMock()
            m.scalar.return_value = v
            return m

        mock_db = AsyncMock()
        mock_db.execute.side_effect = [
            _a([(None, 5, 1000.0), ("HAIR", 3, 2000.0)]),
            _s(25),
        ]

        result = await compute_heatmap(mock_db, "STORE_T1")
        zones = [c.zone_id for c in result.cells]
        assert "HAIR" in zones
        assert None not in zones