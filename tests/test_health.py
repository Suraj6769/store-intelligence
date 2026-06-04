# PROMPT: "Write tests for health endpoint covering uptime, stale feed, and no-data scenarios."
# CHANGES MADE: Added tests for STALE_FEED and NO_DATA states.

import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock
from app.health import check_health


def _make_scalar_result(value):
    mock_result = MagicMock()
    mock_result.scalar.return_value = value
    return mock_result


def _make_row_result(rows):
    mock_result = MagicMock()
    mock_result.all.return_value = rows
    return mock_result


@pytest.mark.asyncio
async def test_health_healthy():
    mock_db = AsyncMock()
    now = datetime.now(timezone.utc)
    mock_db.execute.side_effect = [
        _make_row_result([("STORE_T1",)]),
        _make_scalar_result(now),
    ]
    result = await check_health(mock_db, now)
    assert result.status == "healthy"
    assert result.stores[0].status == "HEALTHY"


@pytest.mark.asyncio
async def test_health_stale():
    mock_db = AsyncMock()
    now = datetime.now(timezone.utc)
    mock_db.execute.side_effect = [
        _make_row_result([("STORE_T1",)]),
        _make_scalar_result(now - timedelta(seconds=700)),
    ]
    result = await check_health(mock_db, now)
    assert result.stores[0].status == "STALE_FEED"


@pytest.mark.asyncio
async def test_health_no_data():
    mock_db = AsyncMock()
    now = datetime.now(timezone.utc)
    mock_db.execute.side_effect = [
        _make_row_result([("STORE_T1",)]),
        _make_scalar_result(None),
    ]
    result = await check_health(mock_db, now)
    assert result.stores[0].status == "NO_DATA"