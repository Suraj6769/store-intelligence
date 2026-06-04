# PROMPT: "Write minimal tests for EventEmitter to cover all emit methods."
# CHANGES MADE: Covered every emit function and flush logic.

import pytest
import json
import os
import tempfile
import shutil
from datetime import datetime, timezone
from pipeline.emit import EventEmitter


class TestEventEmitter:
    def test_emit_entry(self):
        e = EventEmitter("STORE_001")
        ts = datetime.now(timezone.utc)
        e.emit_entry("VIS_a", "CAM_1", ts, 0.9)
        assert e.buffer[0]["event_type"] == "ENTRY"

    def test_emit_exit(self):
        e = EventEmitter("STORE_001")
        ts = datetime.now(timezone.utc)
        e.emit_exit("VIS_a", "CAM_1", ts, 0.85)
        assert e.buffer[0]["event_type"] == "EXIT"

    def test_emit_reentry(self):
        e = EventEmitter("STORE_001")
        ts = datetime.now(timezone.utc)
        e.emit_reentry("VIS_a", "CAM_1", ts, 0.9)
        assert e.buffer[0]["event_type"] == "REENTRY"

    def test_emit_zone_enter(self):
        e = EventEmitter("STORE_001")
        ts = datetime.now(timezone.utc)
        e.emit_zone_enter("VIS_a", "CAM_1", "MAKEUP", ts, 0.9)
        assert e.buffer[0]["zone_id"] == "MAKEUP"

    def test_emit_zone_exit(self):
        e = EventEmitter("STORE_001")
        ts = datetime.now(timezone.utc)
        e.emit_zone_exit("VIS_a", "CAM_1", "MAKEUP", ts, 5000, 0.9)
        assert e.buffer[0]["dwell_ms"] == 5000

    def test_emit_zone_dwell(self):
        e = EventEmitter("STORE_001")
        ts = datetime.now(timezone.utc)
        e.emit_zone_dwell("VIS_a", "CAM_1", "HAIR", ts, 30000, 0.9)
        assert e.buffer[0]["event_type"] == "ZONE_DWELL"

    def test_emit_billing_join(self):
        e = EventEmitter("STORE_001")
        ts = datetime.now(timezone.utc)
        e.emit_billing_join("VIS_a", "CAM_1", ts, 4, 0.9)
        assert e.buffer[0]["metadata"]["queue_depth"] == 4

    def test_emit_billing_abandon(self):
        e = EventEmitter("STORE_001")
        ts = datetime.now(timezone.utc)
        e.emit_billing_abandon("VIS_a", "CAM_1", ts, 0.9)
        assert e.buffer[0]["event_type"] == "BILLING_QUEUE_ABANDON"

    def test_flush_writes_jsonl(self):
        tmpdir = tempfile.mkdtemp()
        path = os.path.join(tmpdir, "events.jsonl")
        try:
            e = EventEmitter("STORE_001", output_path=path, batch_size=2)
            ts = datetime.now(timezone.utc)
            e.emit_entry("VIS_a", "CAM_1", ts, 0.9)
            e.emit_entry("VIS_b", "CAM_1", ts, 0.9)
            assert len(e.buffer) == 0
            with open(path, "r") as f:
                lines = f.readlines()
            assert len(lines) == 2
            assert json.loads(lines[0])["event_type"] == "ENTRY"
        finally:
            shutil.rmtree(tmpdir)