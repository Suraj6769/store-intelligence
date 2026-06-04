"""SQLAlchemy models and async session."""
from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, String, DateTime, Float, Integer, Boolean, JSON, select, func
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import declarative_base

DATABASE_URL = "sqlite+aiosqlite:///data/store_intelligence.db"

Base = declarative_base()

class EventRecord(Base):
    __tablename__ = "events"
    event_id = Column(String, primary_key=True)
    store_id = Column(String, index=True)
    camera_id = Column(String)
    visitor_id = Column(String, index=True)
    event_type = Column(String, index=True)
    timestamp = Column(DateTime, index=True)
    zone_id = Column(String, nullable=True)
    dwell_ms = Column(Integer, default=0)
    is_staff = Column(Boolean, default=False)
    confidence = Column(Float)
    metadata_json = Column(JSON, default=dict)

class VisitorSessionRecord(Base):
    __tablename__ = "sessions"
    visitor_id = Column(String, primary_key=True)
    store_id = Column(String, index=True)
    entry_at = Column(DateTime)
    exit_at = Column(DateTime, nullable=True)
    is_staff = Column(Boolean, default=False)
    converted = Column(Boolean, default=False)

class POSTransactionRecord(Base):
    __tablename__ = "pos_transactions"
    transaction_id = Column(String, primary_key=True)
    store_id = Column(String, index=True)
    timestamp = Column(DateTime, index=True)
    basket_value_inr = Column(Float)

class AnomalyRecord(Base):
    __tablename__ = "anomalies"
    id = Column(String, primary_key=True)
    store_id = Column(String, index=True)
    anomaly_type = Column(String)
    severity = Column(String)
    message = Column(String)
    suggested_action = Column(String)
    detected_at = Column(DateTime, default=datetime.now(timezone.utc))
    metric_value = Column(Float, nullable=True)
    threshold_value = Column(Float, nullable=True)
    resolved = Column(Boolean, default=False)

sync_engine = create_engine(DATABASE_URL.replace("+aiosqlite", ""), echo=False)
Base.metadata.create_all(sync_engine)

async_engine = create_async_engine(DATABASE_URL, echo=False)
async_session = async_sessionmaker(async_engine, expire_on_commit=False)

async def get_db():
    async with async_session() as session:
        yield session
