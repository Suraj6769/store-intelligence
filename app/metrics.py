"""Real-time metric computation - 90-day window for demo data."""
from datetime import datetime, timezone, timedelta
from typing import Dict
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from .database import EventRecord, VisitorSessionRecord, POSTransactionRecord
from .models import MetricsResponse


async def compute_metrics(db: AsyncSession, store_id: str) -> MetricsResponse:
    now = datetime.now(timezone.utc)
    window_start = now - timedelta(days=90)

    visitors_result = await db.execute(
        select(func.count(func.distinct(VisitorSessionRecord.visitor_id)))
        .where(VisitorSessionRecord.store_id == store_id)
        .where(VisitorSessionRecord.is_staff == False)
        .where(VisitorSessionRecord.entry_at >= window_start)
    )
    unique_visitors = visitors_result.scalar() or 0

    converted_result = await db.execute(
        select(func.count(func.distinct(VisitorSessionRecord.visitor_id)))
        .where(VisitorSessionRecord.store_id == store_id)
        .where(VisitorSessionRecord.is_staff == False)
        .where(VisitorSessionRecord.converted == True)
        .where(VisitorSessionRecord.entry_at >= window_start)
    )
    converted = converted_result.scalar() or 0
    conversion_rate = round(converted / unique_visitors, 4) if unique_visitors > 0 else 0.0

    dwell_result = await db.execute(
        select(EventRecord.zone_id, func.avg(EventRecord.dwell_ms))
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.event_type == "ZONE_EXIT")
        .where(EventRecord.timestamp >= window_start)
        .where(EventRecord.is_staff == False)
        .group_by(EventRecord.zone_id)
    )
    avg_dwell: Dict[str, float] = {}
    for row in dwell_result.all():
        zone, val = row
        if zone:
            avg_dwell[zone] = round(float(val or 0), 2)

    queue_result = await db.execute(
        select(EventRecord.metadata_json["queue_depth"])
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.event_type == "BILLING_QUEUE_JOIN")
        .order_by(EventRecord.timestamp.desc())
        .limit(1)
    )
    row = queue_result.scalar()
    queue_depth = int(row) if row else 0

    abandon_result = await db.execute(
        select(func.count(EventRecord.event_id))
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.event_type == "BILLING_QUEUE_ABANDON")
        .where(EventRecord.timestamp >= window_start)
    )
    abandoned = abandon_result.scalar() or 0
    total_billing = abandoned + converted
    abandonment_rate = round(abandoned / total_billing, 4) if total_billing > 0 else 0.0

    pos_result = await db.execute(
        select(func.count(POSTransactionRecord.transaction_id), func.sum(POSTransactionRecord.basket_value_inr))
        .where(POSTransactionRecord.store_id == store_id)
        .where(POSTransactionRecord.timestamp >= window_start)
    )
    pos_count, pos_sum = pos_result.one_or_none() or (0, 0.0)

    return MetricsResponse(
        store_id=store_id,
        computed_at=now,
        unique_visitors=unique_visitors,
        conversion_rate=conversion_rate,
        avg_dwell_ms=avg_dwell,
        queue_depth=queue_depth,
        abandonment_rate=abandonment_rate,
        total_transactions=pos_count or 0,
        total_sales_inr=round(pos_sum or 0.0, 2)
    )
