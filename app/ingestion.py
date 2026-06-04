"""Event ingestion with deduplication and idempotency."""
from typing import List, Dict, Any
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from .database import EventRecord, VisitorSessionRecord
from .models import StoreEvent, IngestResponse


async def ingest_events(db: AsyncSession, events: List[StoreEvent]) -> IngestResponse:
    ingested = 0
    duplicates = 0
    errors = 0
    error_details: List[Dict[str, Any]] = []

    event_ids = [e.event_id for e in events]
    if event_ids:
        result = await db.execute(select(EventRecord.event_id).where(EventRecord.event_id.in_(event_ids)))
        existing = {r[0] for r in result.all()}
    else:
        existing = set()

    for evt in events:
        if evt.event_id in existing:
            duplicates += 1
            continue
        try:
            record = EventRecord(
                event_id=evt.event_id,
                store_id=evt.store_id,
                camera_id=evt.camera_id,
                visitor_id=evt.visitor_id,
                event_type=evt.event_type,
                timestamp=evt.timestamp,
                zone_id=evt.zone_id,
                dwell_ms=evt.dwell_ms,
                is_staff=evt.is_staff,
                confidence=evt.confidence,
                metadata_json=evt.metadata.model_dump()
            )
            db.add(record)

            if evt.event_type in ("ENTRY", "REENTRY"):
                sess = await db.get(VisitorSessionRecord, evt.visitor_id)
                if not sess:
                    sess = VisitorSessionRecord(
                        visitor_id=evt.visitor_id,
                        store_id=evt.store_id,
                        entry_at=evt.timestamp,
                        is_staff=evt.is_staff
                    )
                    db.add(sess)
                else:
                    sess.entry_at = evt.timestamp
                    sess.is_staff = evt.is_staff
                    sess.exit_at = None  # <-- CRITICAL: clear exit on re-entry

            ingested += 1
        except Exception as exc:
            errors += 1
            error_details.append({"event_id": evt.event_id, "error": str(exc)})

    await db.commit()
    return IngestResponse(ingested=ingested, duplicates=duplicates, errors=errors, error_details=error_details)
