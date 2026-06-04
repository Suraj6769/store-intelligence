"""Pydantic schemas for API and events."""
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class EventMetadata(BaseModel):
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: int = 0


class StoreEvent(BaseModel):
    event_id: str
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: str = Field(..., pattern="^(ENTRY|EXIT|REENTRY|ZONE_ENTER|ZONE_EXIT|ZONE_DWELL|BILLING_QUEUE_JOIN|BILLING_QUEUE_ABANDON)$")
    timestamp: datetime
    zone_id: Optional[str] = None
    dwell_ms: int = 0
    is_staff: bool = False
    confidence: float = Field(..., ge=0.0, le=1.0)
    metadata: EventMetadata = EventMetadata()


class IngestRequest(BaseModel):
    events: List[StoreEvent] = Field(..., max_length=500)


class IngestResponse(BaseModel):
    ingested: int
    duplicates: int
    errors: int
    error_details: List[Dict[str, Any]] = []


class MetricsResponse(BaseModel):
    store_id: str
    computed_at: datetime
    unique_visitors: int
    conversion_rate: float
    avg_dwell_ms: Dict[str, float]
    queue_depth: int
    abandonment_rate: float
    total_transactions: int
    total_sales_inr: float


class FunnelStage(BaseModel):
    stage: str
    count: int
    drop_off_from_previous: Optional[float] = None
    drop_off_from_entry: float


class FunnelResponse(BaseModel):
    store_id: str
    window_start: datetime
    window_end: datetime
    stages: List[FunnelStage]


class HeatmapCell(BaseModel):
    zone_id: str
    visit_frequency: int
    avg_dwell_ms: float
    normalized_score: int


class HeatmapResponse(BaseModel):
    store_id: str
    data_confidence: str
    cells: List[HeatmapCell]


class AnomalyItem(BaseModel):
    anomaly_type: str
    severity: str = Field(..., pattern="^(INFO|WARN|CRITICAL)$")
    message: str
    suggested_action: str
    detected_at: datetime
    metric_value: Optional[float] = None
    threshold_value: Optional[float] = None


class AnomaliesResponse(BaseModel):
    store_id: str
    anomalies: List[AnomalyItem]


class HealthStoreStatus(BaseModel):
    store_id: str
    last_event_at: Optional[datetime] = None
    status: str


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: float
    stores: List[HealthStoreStatus]
