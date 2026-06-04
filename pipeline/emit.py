"""Event schema emission and batch buffering."""
import json
import uuid
from datetime import datetime, timezone
from typing import List, Optional
from pathlib import Path


class EventEmitter:
    def __init__(self, store_id: str, output_path: Optional[str] = None, batch_size: int = 100):
        self.store_id = store_id
        self.output_path = Path(output_path) if output_path else None
        self.batch_size = batch_size
        self.buffer: List[dict] = []
        self._seq_counters: dict[str, int] = {}

    def _next_seq(self, visitor_id: str) -> int:
        self._seq_counters[visitor_id] = self._seq_counters.get(visitor_id, 0) + 1
        return self._seq_counters[visitor_id]

    def _base_event(self, visitor_id: str, camera_id: str, event_type: str, timestamp: datetime, confidence: float) -> dict:
        return {
            "event_id": str(uuid.uuid4()),
            "store_id": self.store_id,
            "camera_id": camera_id,
            "visitor_id": visitor_id,
            "event_type": event_type,
            "timestamp": timestamp.isoformat(),
            "zone_id": None,
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": round(float(confidence), 3),
            "metadata": {
                "queue_depth": None,
                "sku_zone": None,
                "session_seq": self._next_seq(visitor_id)
            }
        }

    def emit_entry(self, visitor_id: str, camera_id: str, timestamp: datetime, confidence: float):
        evt = self._base_event(visitor_id, camera_id, "ENTRY", timestamp, confidence)
        self.buffer.append(evt)
        self._maybe_flush()

    def emit_exit(self, visitor_id: str, camera_id: str, timestamp: datetime, confidence: float):
        evt = self._base_event(visitor_id, camera_id, "EXIT", timestamp, confidence)
        self.buffer.append(evt)
        self._maybe_flush()

    def emit_reentry(self, visitor_id: str, camera_id: str, timestamp: datetime, confidence: float):
        evt = self._base_event(visitor_id, camera_id, "REENTRY", timestamp, confidence)
        self.buffer.append(evt)
        self._maybe_flush()

    def emit_zone_enter(self, visitor_id: str, camera_id: str, zone_name: str, timestamp: datetime, confidence: float):
        evt = self._base_event(visitor_id, camera_id, "ZONE_ENTER", timestamp, confidence)
        evt["zone_id"] = zone_name
        evt["metadata"]["sku_zone"] = zone_name
        self.buffer.append(evt)
        self._maybe_flush()

    def emit_zone_exit(self, visitor_id: str, camera_id: str, zone_name: str, timestamp: datetime, dwell_ms: int, confidence: float):
        evt = self._base_event(visitor_id, camera_id, "ZONE_EXIT", timestamp, confidence)
        evt["zone_id"] = zone_name
        evt["dwell_ms"] = dwell_ms
        evt["metadata"]["sku_zone"] = zone_name
        self.buffer.append(evt)
        self._maybe_flush()

    def emit_zone_dwell(self, visitor_id: str, camera_id: str, zone_name: str, timestamp: datetime, dwell_ms: int, confidence: float):
        evt = self._base_event(visitor_id, camera_id, "ZONE_DWELL", timestamp, confidence)
        evt["zone_id"] = zone_name
        evt["dwell_ms"] = dwell_ms
        evt["metadata"]["sku_zone"] = zone_name
        self.buffer.append(evt)
        self._maybe_flush()

    def emit_billing_join(self, visitor_id: str, camera_id: str, timestamp: datetime, queue_depth: int, confidence: float):
        evt = self._base_event(visitor_id, camera_id, "BILLING_QUEUE_JOIN", timestamp, confidence)
        evt["zone_id"] = "BILLING"
        evt["metadata"]["queue_depth"] = queue_depth
        self.buffer.append(evt)
        self._maybe_flush()

    def emit_billing_abandon(self, visitor_id: str, camera_id: str, timestamp: datetime, confidence: float):
        evt = self._base_event(visitor_id, camera_id, "BILLING_QUEUE_ABANDON", timestamp, confidence)
        evt["zone_id"] = "BILLING"
        self.buffer.append(evt)
        self._maybe_flush()

    def _maybe_flush(self):
        if len(self.buffer) >= self.batch_size:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        if self.output_path:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.output_path, "a", encoding="utf-8") as f:
                for evt in self.buffer:
                    f.write(json.dumps(evt, default=str) + "\n")
        self.buffer.clear()
