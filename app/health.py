"""Health check with stale feed detection."""
from datetime import datetime, timezone, timedelta
from typing import List
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from .database import EventRecord
from .models import HealthResponse, HealthStoreStatus


async def check_health(db: AsyncSession, start_time: datetime) -> HealthResponse:
    now = datetime.now(timezone.utc)
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=timezone.utc)
    uptime = (now - start_time).total_seconds()

    stores_result = await db.execute(select(func.distinct(EventRecord.store_id)))
    store_ids = [r[0] for r in stores_result.all() if r[0]]

    statuses: List[HealthStoreStatus] = []
    for sid in store_ids:
        last_evt = await db.execute(
            select(EventRecord.timestamp)
            .where(EventRecord.store_id == sid)
            .order_by(EventRecord.timestamp.desc())
            .limit(1)
        )
        last_ts = last_evt.scalar()
        if last_ts is None:
            status = "NO_DATA"
        else:
            if last_ts.tzinfo is None:
                last_ts = last_ts.replace(tzinfo=timezone.utc)
            if (now - last_ts).total_seconds() > 600:
                status = "STALE_FEED"
            else:
                status = "HEALTHY"
        statuses.append(HealthStoreStatus(store_id=sid, last_event_at=last_ts, status=status))

    return HealthResponse(status="healthy", uptime_seconds=uptime, stores=statuses)
