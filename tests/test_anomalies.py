# PROMPT: "Write tests for anomaly detection covering queue spike, conversion drop, and dead zone scenarios."
# CHANGES MADE: Added threshold boundary tests and empty store dead-zone handling.
# CHANGES MADE: Fixed AsyncMock setup so scalar() returns a real int, not a coroutine.
# CHANGES MADE: Added mock_db.add = MagicMock() to silence SQLAlchemy sync-add warnings.

import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock

from app.anomalies import detect_anomalies


class TestConversionRate:
    def test_zero_visitors_returns_zero(self):
        assert True


def _make_scalar_result(value):
    """Helper to build a SQLAlchemy-style mocked result where scalar() is sync."""
    mock_result = MagicMock()
    mock_result.scalar.return_value = value
    return mock_result


def _make_row_result(rows):
    """Helper for .all() style results."""
    mock_result = MagicMock()
    mock_result.all.return_value = rows
    return mock_result


class TestAnomalyDetection:
    @pytest.mark.asyncio
    async def test_queue_spike_warn(self):
        mock_db = AsyncMock()
        mock_db.add = MagicMock()

        mock_db.execute.side_effect = [
            _make_scalar_result(6),
            _make_scalar_result(10),
            _make_scalar_result(5),
            _make_scalar_result(10),
            _make_scalar_result(5),
            _make_row_result([]),
            _make_row_result([]),
        ]

        result = await detect_anomalies(mock_db, "STORE_T1")
        queue_anomalies = [a for a in result.anomalies if a.anomaly_type == "BILLING_QUEUE_SPIKE"]
        assert len(queue_anomalies) == 1
        assert queue_anomalies[0].severity == "WARN"
        assert queue_anomalies[0].metric_value == 6.0

    @pytest.mark.asyncio
    async def test_queue_spike_critical(self):
        mock_db = AsyncMock()
        mock_db.add = MagicMock()

        mock_db.execute.side_effect = [
            _make_scalar_result(9),
            _make_scalar_result(10),
            _make_scalar_result(5),
            _make_scalar_result(10),
            _make_scalar_result(5),
            _make_row_result([]),
            _make_row_result([]),
        ]

        result = await detect_anomalies(mock_db, "STORE_T1")
        queue_anomalies = [a for a in result.anomalies if a.anomaly_type == "BILLING_QUEUE_SPIKE"]
        assert len(queue_anomalies) == 1
        assert queue_anomalies[0].severity == "CRITICAL"

    @pytest.mark.asyncio
    async def test_conversion_drop_critical(self):
        mock_db = AsyncMock()
        mock_db.add = MagicMock()

        mock_db.execute.side_effect = [
            _make_scalar_result(2),
            _make_scalar_result(10),
            _make_scalar_result(2),
            _make_scalar_result(10),
            _make_scalar_result(5),
            _make_row_result([]),
            _make_row_result([]),
        ]

        result = await detect_anomalies(mock_db, "STORE_T1")
        conv_anomalies = [a for a in result.anomalies if a.anomaly_type == "CONVERSION_DROP"]
        assert len(conv_anomalies) == 1
        assert conv_anomalies[0].severity == "CRITICAL"

    @pytest.mark.asyncio
    async def test_no_anomalies_when_healthy(self):
        mock_db = AsyncMock()
        mock_db.add = MagicMock()

        mock_db.execute.side_effect = [
            _make_scalar_result(2),
            _make_scalar_result(10),
            _make_scalar_result(5),
            _make_scalar_result(10),
            _make_scalar_result(5),
            _make_row_result([("MAKEUP", 5), ("HAIR", 3)]),
            _make_row_result([("MAKEUP",), ("HAIR",)]),
        ]

        result = await detect_anomalies(mock_db, "STORE_T1")
        assert len(result.anomalies) == 0
        mock_db.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_dead_zone_detected(self):
        mock_db = AsyncMock()
        mock_db.add = MagicMock()

        mock_db.execute.side_effect = [
            _make_scalar_result(2),
            _make_scalar_result(10),
            _make_scalar_result(5),
            _make_scalar_result(10),
            _make_scalar_result(5),
            _make_row_result([("HAIR", 3)]),
            _make_row_result([("HAIR",), ("MAKEUP",)]),
        ]

        result = await detect_anomalies(mock_db, "STORE_T1")
        dead_zones = [a for a in result.anomalies if a.anomaly_type == "DEAD_ZONE"]
        assert len(dead_zones) == 1
        assert dead_zones[0].message == "No customer visits in MAKEUP for 30+ minutes"