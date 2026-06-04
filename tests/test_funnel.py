# PROMPT: "Write tests for funnel computation covering monotonic drop-off and zero-entry edge cases."
# CHANGES MADE: Added tests for stages and drop-off percentages.

import pytest
from unittest.mock import AsyncMock, MagicMock
from app.funnel import compute_funnel


def _make_scalar_result(value):
    mock_result = MagicMock()
    mock_result.scalar.return_value = value
    return mock_result


@pytest.mark.asyncio
async def test_funnel_typical_flow():
    mock_db = AsyncMock()
    mock_db.execute.side_effect = [
        _make_scalar_result(100),
        _make_scalar_result(80),
        _make_scalar_result(40),
        _make_scalar_result(25),
    ]

    result = await compute_funnel(mock_db, "STORE_T1")
    stages = {s.stage: s for s in result.stages}
    assert stages["Entry"].count == 100
    assert stages["Zone Visit"].count == 80
    assert stages["Billing Queue"].count == 40
    assert stages["Purchase"].count == 25
    assert stages["Purchase"].drop_off_from_entry == 0.75


@pytest.mark.asyncio
async def test_funnel_zero_entries():
    mock_db = AsyncMock()
    mock_db.execute.side_effect = [
        _make_scalar_result(0),
        _make_scalar_result(0),
        _make_scalar_result(0),
        _make_scalar_result(0),
    ]

    result = await compute_funnel(mock_db, "STORE_T1")
    stages = {s.stage: s for s in result.stages}
    assert stages["Entry"].count == 0
    assert stages["Entry"].drop_off_from_entry == 0.0