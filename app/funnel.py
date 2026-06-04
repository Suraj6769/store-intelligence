"""Session-based conversion funnel - monotonic drop-off."""
from datetime import datetime, timezone, timedelta
from typing import List
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from .database import EventRecord, VisitorSessionRecord
from .models import FunnelResponse, FunnelStage


async def compute_funnel(db: AsyncSession, store_id: str, window_hours: int = 2160) -> FunnelResponse:
    now = datetime.now(timezone.utc)
    window_start = now - timedelta(hours=window_hours)

    entry_result = await db.execute(
        select(func.count(func.distinct(EventRecord.visitor_id)))
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.event_type.in_(["ENTRY", "REENTRY"]))
        .where(EventRecord.timestamp >= window_start)
        .where(EventRecord.is_staff == False)
    )
    entry_count = entry_result.scalar() or 0

    zone_result = await db.execute(
        select(func.count(func.distinct(EventRecord.visitor_id)))
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]))
        .where(EventRecord.timestamp >= window_start)
        .where(EventRecord.is_staff == False)
    )
    zone_count = zone_result.scalar() or 0

    billing_result = await db.execute(
        select(func.count(func.distinct(EventRecord.visitor_id)))
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.event_type == "BILLING_QUEUE_JOIN")
        .where(EventRecord.timestamp >= window_start)
        .where(EventRecord.is_staff == False)
    )
    billing_count = billing_result.scalar() or 0

    purchase_result = await db.execute(
        select(func.count(VisitorSessionRecord.visitor_id))
        .where(VisitorSessionRecord.store_id == store_id)
        .where(VisitorSessionRecord.converted == True)
        .where(VisitorSessionRecord.entry_at >= window_start)
        .where(VisitorSessionRecord.is_staff == False)
    )
    purchase_count = purchase_result.scalar() or 0

    zone_count = min(zone_count, entry_count)
    billing_count = min(billing_count, zone_count)
    purchase_count = min(purchase_count, billing_count)

    stages = []
    prev = entry_count
    for name, count in [
        ("Entry", entry_count),
        ("Zone Visit", zone_count),
        ("Billing Queue", billing_count),
        ("Purchase", purchase_count)
    ]:
        drop_prev = None if name == "Entry" else round((prev - count) / prev, 4) if prev > 0 else 0.0
        drop_entry = round((entry_count - count) / entry_count, 4) if entry_count > 0 else 0.0
        stages.append(FunnelStage(
            stage=name, count=count,
            drop_off_from_previous=drop_prev,
            drop_off_from_entry=drop_entry
        ))
        prev = count

    return FunnelResponse(store_id=store_id, window_start=window_start, window_end=now, stages=stages)
