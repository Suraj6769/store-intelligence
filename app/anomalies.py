"""Anomaly detection - 90-day window."""
from datetime import datetime, timezone, timedelta
from typing import List
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from .database import EventRecord, VisitorSessionRecord, POSTransactionRecord, AnomalyRecord
from .models import AnomaliesResponse, AnomalyItem
import uuid


async def detect_anomalies(db: AsyncSession, store_id: str) -> AnomaliesResponse:
    now = datetime.now(timezone.utc)
    window_start = now - timedelta(days=90)
    week_ago = now - timedelta(days=7)

    anomalies: List[AnomalyItem] = []

    queue_result = await db.execute(
        select(EventRecord.metadata_json["queue_depth"])
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.event_type == "BILLING_QUEUE_JOIN")
        .order_by(EventRecord.timestamp.desc())
        .limit(1)
    )
    qd = queue_result.scalar()
    current_queue = int(qd) if qd else 0
    if current_queue >= 5:
        anomalies.append(AnomalyItem(
            anomaly_type="BILLING_QUEUE_SPIKE",
            severity="WARN" if current_queue < 8 else "CRITICAL",
            message=f"Billing queue depth is {current_queue}",
            suggested_action="Open additional billing counter or deploy floor staff to assist.",
            detected_at=now,
            metric_value=float(current_queue),
            threshold_value=5.0
        ))

    today_conv = await _conversion_rate(db, store_id, week_ago, now)
    week_conv = await _conversion_rate(db, store_id, window_start, week_ago)
    if week_conv > 0 and today_conv < week_conv * 0.8:
        anomalies.append(AnomalyItem(
            anomaly_type="CONVERSION_DROP",
            severity="CRITICAL" if today_conv < week_conv * 0.6 else "WARN",
            message=f"Conversion rate {today_conv:.1%} vs 7-day avg {week_conv:.1%}",
            suggested_action="Check staffing levels, stock availability, and billing wait times.",
            detected_at=now,
            metric_value=today_conv,
            threshold_value=week_conv
        ))

    thirty_min_ago = now - timedelta(minutes=30)
    zone_result = await db.execute(
        select(EventRecord.zone_id, func.count(func.distinct(EventRecord.visitor_id)))
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]))
        .where(EventRecord.timestamp >= thirty_min_ago)
        .where(EventRecord.is_staff == False)
        .group_by(EventRecord.zone_id)
    )
    active_zones = {row[0] for row in zone_result.all() if row[0]}
    all_zones_result = await db.execute(
        select(func.distinct(EventRecord.zone_id))
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.timestamp >= window_start)
    )
    all_zones = {r[0] for r in all_zones_result.all() if r[0]}
    dead_zones = all_zones - active_zones
    for dz in dead_zones:
        anomalies.append(AnomalyItem(
            anomaly_type="DEAD_ZONE",
            severity="INFO",
            message=f"No customer visits in {dz} for 30+ minutes",
            suggested_action="Review zone layout, promotions, or staff engagement.",
            detected_at=now,
            metric_value=0.0,
            threshold_value=1.0
        ))

    for anom in anomalies:
        rec = AnomalyRecord(
            id=str(uuid.uuid4()),
            store_id=store_id,
            anomaly_type=anom.anomaly_type,
            severity=anom.severity,
            message=anom.message,
            suggested_action=anom.suggested_action,
            detected_at=anom.detected_at,
            metric_value=anom.metric_value,
            threshold_value=anom.threshold_value
        )
        db.add(rec)
    await db.commit()

    return AnomaliesResponse(store_id=store_id, anomalies=anomalies)


async def _conversion_rate(db, store_id, start, end):
    visitors = await db.execute(
        select(func.count(func.distinct(VisitorSessionRecord.visitor_id)))
        .where(VisitorSessionRecord.store_id == store_id)
        .where(VisitorSessionRecord.is_staff == False)
        .where(VisitorSessionRecord.entry_at >= start)
        .where(VisitorSessionRecord.entry_at < end)
    )
    v = visitors.scalar() or 0
    converted = await db.execute(
        select(func.count(VisitorSessionRecord.visitor_id))
        .where(VisitorSessionRecord.store_id == store_id)
        .where(VisitorSessionRecord.converted == True)
        .where(VisitorSessionRecord.is_staff == False)
        .where(VisitorSessionRecord.entry_at >= start)
        .where(VisitorSessionRecord.entry_at < end)
    )
    c = converted.scalar() or 0
    return c / v if v > 0 else 0.0
