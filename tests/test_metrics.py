# PROMPT: "Write tests for metrics computation covering conversion rate, dwell times, and zero-visitor edge cases."
# CHANGES MADE: Added mock-based tests for compute_metrics with full and zero scenarios.

import pytest
from unittest.mock import AsyncMock, MagicMock
from app.metrics import compute_metrics


def _make_scalar_result(value):
    mock_result = MagicMock()
    mock_result.scalar.return_value = value
    return mock_result


def _make_row_result(rows):
    mock_result = MagicMock()
    mock_result.all.return_value = rows
    return mock_result


def _make_one_result(value):
    mock_result = MagicMock()
    mock_result.one_or_none.return_value = value
    return mock_result


@pytest.mark.asyncio
async def test_metrics_full_scenario():
    mock_db = AsyncMock()
    mock_db.execute.side_effect = [
        _make_scalar_result(10),
        _make_scalar_result(4),
        _make_row_result([("MAKEUP", 120000.0), ("HAIR", 60000.0)]),
        _make_scalar_result(3),
        _make_scalar_result(2),
        _make_one_result((5, 1500.0)),
    ]

    result = await compute_metrics(mock_db, "STORE_T1")
    assert result.unique_visitors == 10
    assert result.conversion_rate == 0.4
    assert result.queue_depth == 3
    assert result.total_transactions == 5
    assert result.total_sales_inr == 1500.0
    assert "MAKEUP" in result.avg_dwell_ms


@pytest.mark.asyncio
async def test_metrics_zero_visitors():
    mock_db = AsyncMock()
    mock_db.execute.side_effect = [
        _make_scalar_result(0),
        _make_scalar_result(0),
        _make_row_result([]),
        _make_scalar_result(None),
        _make_scalar_result(0),
        _make_one_result((0, 0.0)),
    ]

    result = await compute_metrics(mock_db, "STORE_EMPTY")
    assert result.unique_visitors == 0
    assert result.conversion_rate == 0.0
    assert result.total_transactions == 0
    assert result.abandonment_rate == 0.0