"""Zone visit frequency + avg dwell normalized 0-100."""
from datetime import datetime, timezone, timedelta
from typing import List
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from .database import EventRecord, VisitorSessionRecord
from .models import HeatmapResponse, HeatmapCell


async def compute_heatmap(db: AsyncSession, store_id: str, window_hours: int = 2160) -> HeatmapResponse:
    window_start = datetime.now(timezone.utc) - timedelta(hours=window_hours)

    result = await db.execute(
        select(
            EventRecord.zone_id,
            func.count(func.distinct(EventRecord.visitor_id)),
            func.avg(EventRecord.dwell_ms)
        )
        .where(EventRecord.store_id == store_id)
        .where(EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]))
        .where(EventRecord.timestamp >= window_start)
        .where(EventRecord.is_staff == False)
        .group_by(EventRecord.zone_id)
    )
    rows = result.all()

    total_sessions_result = await db.execute(
        select(func.count(VisitorSessionRecord.visitor_id))
        .where(VisitorSessionRecord.store_id == store_id)
        .where(VisitorSessionRecord.entry_at >= window_start)
        .where(VisitorSessionRecord.is_staff == False)
    )
    total_sessions = total_sessions_result.scalar() or 0

    cells: List[HeatmapCell] = []
    max_freq = max((r[1] for r in rows if r[1]), default=1)
    for zone_id, freq, avg_dwell in rows:
        if not zone_id:
            continue
        norm = min(100, int((freq / max_freq) * 100)) if max_freq > 0 else 0
        cells.append(HeatmapCell(
            zone_id=zone_id,
            visit_frequency=freq or 0,
            avg_dwell_ms=round(float(avg_dwell or 0), 2),
            normalized_score=norm
        ))

    confidence = "HIGH" if total_sessions >= 20 else "LOW"
    return HeatmapResponse(store_id=store_id, data_confidence=confidence, cells=cells)
