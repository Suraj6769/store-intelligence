"""Load POS CSV with deduplication and conflict handling."""
import pandas as pd
from datetime import datetime, timezone, timedelta
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from .database import POSTransactionRecord, VisitorSessionRecord, EventRecord


async def load_pos_csv(db: AsyncSession, path: str, store_id: str):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(
        df["order_date"] + " " + df["order_time"],
        format="%d-%m-%Y %H:%M:%S", errors="coerce"
    )
    
    # Auto-detect invoice column: organizers use 'order_id', PDF says 'invoice_number'
    invoice_col = "invoice_number" if "invoice_number" in df.columns else "order_id"
    
    df = df.dropna(subset=["timestamp", invoice_col])
    grouped = df.groupby(invoice_col).agg({
        "timestamp": "first",
        "total_amount": "sum",
        "store_id": "first"
    }).reset_index()

    all_ids = [str(row[invoice_col]) for _, row in grouped.iterrows()]
    existing_result = await db.execute(
        select(POSTransactionRecord.transaction_id)
        .where(POSTransactionRecord.transaction_id.in_(all_ids))
    )
    existing = {r[0] for r in existing_result.all()}

    inserted = 0
    skipped = 0
    for _, row in grouped.iterrows():
        txn_id = str(row[invoice_col])
        if txn_id in existing:
            skipped += 1
            continue
        txn = POSTransactionRecord(
            transaction_id=txn_id,
            store_id=row.get("store_id", store_id),
            timestamp=row["timestamp"],
            basket_value_inr=float(row["total_amount"] or 0)
        )
        db.add(txn)
        inserted += 1
    await db.commit()

    txns = await db.execute(
        select(POSTransactionRecord)
        .where(POSTransactionRecord.store_id == store_id)
        .where(POSTransactionRecord.timestamp >= datetime.now(timezone.utc) - timedelta(days=1))
    )
    converted_count = 0
    for txn in txns.scalars():
        window_start = txn.timestamp - timedelta(minutes=5)
        billing_visitors = await db.execute(
            select(func.distinct(EventRecord.visitor_id))
            .where(EventRecord.store_id == store_id)
            .where(EventRecord.event_type == "BILLING_QUEUE_JOIN")
            .where(EventRecord.timestamp >= window_start)
            .where(EventRecord.timestamp <= txn.timestamp)
        )
        for (vid,) in billing_visitors.all():
            sess = await db.get(VisitorSessionRecord, vid)
            if sess and not sess.converted:
                sess.converted = True
                converted_count += 1
    await db.commit()

    return {"status": "loaded", "store_id": store_id, "inserted": inserted, "skipped_duplicates": skipped, "sessions_converted": converted_count}