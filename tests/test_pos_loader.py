# PROMPT: "Write tests for POS CSV loader covering deduplication, session conversion, and edge cases."
# CHANGES MADE: Mocked pandas and async SQLAlchemy to test load logic without real DB.

import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, AsyncMock
import pandas as pd


@pytest.mark.asyncio
async def test_load_pos_inserts_new():
    from app.pos_loader import load_pos_csv

    df = pd.DataFrame({
        "order_date": ["10-04-2026"],
        "order_time": ["10:00:00"],
        "invoice_number": ["INV001"],
        "total_amount": [100.0],
        "store_id": ["STORE_T1"]
    })

    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    exec1 = MagicMock()
    exec1.all.return_value = []
    exec2 = MagicMock()
    txn_mock = MagicMock()
    txn_mock.timestamp = datetime.now(timezone.utc)
    exec2.scalars.return_value = [txn_mock]
    exec3 = MagicMock()
    exec3.all.return_value = []
    mock_db.execute.side_effect = [exec1, exec2, exec3]
    mock_db.get.return_value = None

    with patch("app.pos_loader.pd.read_csv", return_value=df):
        result = await load_pos_csv(mock_db, "dummy.csv", "STORE_T1")
        assert result["inserted"] == 1
        assert result["skipped_duplicates"] == 0


@pytest.mark.asyncio
async def test_load_pos_skips_duplicates():
    from app.pos_loader import load_pos_csv

    df = pd.DataFrame({
        "order_date": ["10-04-2026"],
        "order_time": ["10:00:00"],
        "invoice_number": ["INV001"],
        "total_amount": [100.0],
        "store_id": ["STORE_T1"]
    })

    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.add = MagicMock()
    exec1 = MagicMock()
    exec1.all.return_value = [("INV001",)]
    mock_db.execute.return_value = exec1

    with patch("app.pos_loader.pd.read_csv", return_value=df):
        result = await load_pos_csv(mock_db, "dummy.csv", "STORE_T1")
        assert result["inserted"] == 0
        assert result["skipped_duplicates"] == 1


@pytest.mark.asyncio
async def test_load_pos_converts_session():
    from app.pos_loader import load_pos_csv
    from app.database import VisitorSessionRecord

    df = pd.DataFrame({
        "order_date": ["10-04-2026"],
        "order_time": ["10:00:00"],
        "invoice_number": ["INV001"],
        "total_amount": [100.0],
        "store_id": ["STORE_T1"]
    })

    mock_db = AsyncMock()
    exec1 = MagicMock()
    mock_db.add = MagicMock()
    exec1.all.return_value = []
    exec2 = MagicMock()
    txn_mock = MagicMock()
    txn_mock.timestamp = datetime.now(timezone.utc)
    exec2.scalars.return_value = [txn_mock]
    exec3 = MagicMock()
    exec3.all.return_value = [("VIS_1",)]
    mock_db.execute.side_effect = [exec1, exec2, exec3]

    fake_session = VisitorSessionRecord(visitor_id="VIS_1", store_id="STORE_T1")
    fake_session.converted = False
    mock_db.get.return_value = fake_session

    with patch("app.pos_loader.pd.read_csv", return_value=df):
        result = await load_pos_csv(mock_db, "dummy.csv", "STORE_T1")
        assert result["sessions_converted"] == 1
        assert fake_session.converted is True