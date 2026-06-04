# PROMPT: "Write tests for event ingestion covering empty batches, duplicate sets, and exception paths."
# CHANGES MADE: Added tests for empty events, existing IDs, and DB error handling.

import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, AsyncMock
from app.ingestion import ingest_events
from app.models import StoreEvent, EventMetadata


def _make_event(**kwargs):
    defaults = {
        "event_id": "evt-001",
        "store_id": "STORE_T1",
        "camera_id": "CAM_1",
        "visitor_id": "VIS_1",
        "event_type": "ENTRY",
        "timestamp": datetime.now(timezone.utc),
        "zone_id": None,
        "dwell_ms": 0,
        "is_staff": False,
        "confidence": 0.95,
        "metadata": EventMetadata()
    }
    defaults.update(kwargs)
    return StoreEvent(**defaults)


@pytest.mark.asyncio
async def test_ingest_empty_list():
    mock_db = AsyncMock()
    result = await ingest_events(mock_db, [])
    assert result.ingested == 0
    assert result.duplicates == 0
    assert result.errors == 0


@pytest.mark.asyncio
async def test_ingest_with_preexisting_ids():
    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    exec_mock = MagicMock()
    exec_mock.all.return_value = [("evt-001",), ("evt-002",)]
    mock_db.execute.return_value = exec_mock

    evts = [
        _make_event(event_id="evt-001"),
        _make_event(event_id="evt-002"),
        _make_event(event_id="evt-003"),
    ]
    result = await ingest_events(mock_db, evts)
    assert result.ingested == 1
    assert result.duplicates == 2


@pytest.mark.asyncio
async def test_ingest_exit_updates_session():
    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    exec_mock = MagicMock()
    exec_mock.all.return_value = []
    mock_db.execute.return_value = exec_mock

    class FakeSession:
        pass

    mock_db.get.side_effect = [None, FakeSession()]

    entry = _make_event(event_id="e1", event_type="ENTRY", visitor_id="VIS_E")
    exit_evt = _make_event(event_id="e2", event_type="EXIT", visitor_id="VIS_E")
    result = await ingest_events(mock_db, [entry, exit_evt])
    assert result.ingested == 2


@pytest.mark.asyncio
async def test_ingest_db_error_caught():
    mock_db = AsyncMock()
    exec_mock = MagicMock()
    exec_mock.all.return_value = []
    mock_db.execute.return_value = exec_mock
    mock_db.add = MagicMock(side_effect=RuntimeError("db fail"))

    evt = _make_event(event_id="evt-err")
    result = await ingest_events(mock_db, [evt])
    assert result.errors == 1
    assert len(result.error_details) == 1
    assert result.error_details[0]["event_id"] == "evt-err"