# Store Intelligence API

End-to-end store analytics: raw CCTV → structured events → live REST API.

## Quick Start (5 commands)

```bash
git clone <repo>
cd store-intelligence
# 1. Place CCTV clips in ./clips/ and POS CSV in ./data/
# 2. Build & start API
docker-compose up --build
# 3. Run detection pipeline
python -m pipeline.run_pipeline --config config/cameras.yaml --clips clips/ --output events/ --store-id STORE_BLR_002 --start-time "2026-04-10T10:00:00"
# 4. Ingest events into API
curl -X POST http://localhost:8000/events/ingest   -H "Content-Type: application/json"   -d @events/store_events.jsonl
# 5. Check metrics
curl http://localhost:8000/stores/STORE_BLR_002/metrics
```

## Architecture

- **pipeline/**: YOLOv8 + manual IOU tracker + deep Re-ID + staff uniform classifier
- **app/**: FastAPI ingestion, real-time metrics, funnel, heatmap, anomalies
- **tests/**: pytest suite with edge cases (empty store, all-staff, re-entry, zero purchases)
- **dashboard/**: Live terminal dashboard + video overlay visualization

## Detection Pipeline

```bash
python -m pipeline.run_pipeline   --config config/cameras.yaml   --clips /path/to/clips/   --output events/   --store-id STORE_BLR_002   --start-time "2026-04-10T10:00:00"
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `POST /events/ingest` | Batch ingest up to 500 events |
| `GET /stores/{id}/metrics` | Visitors, conversion, dwell, queue, abandonment |
| `GET /stores/{id}/funnel` | Entry → Zone → Billing → Purchase drop-off |
| `GET /stores/{id}/heatmap` | Zone frequency + avg dwell (0-100) |
| `GET /stores/{id}/anomalies` | Active anomalies with severity & action |
| `GET /health` | Service status, last event ts, stale warnings |

## Testing

```bash
python -m pytest tests/ -v
```

## Live Dashboard (Part E Bonus)

Simulated real-time replay with terminal dashboard.

```bash
# Terminal 1: Start API
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Replay events
python -m dashboard.live_replay

# Terminal 3: Live dashboard
python -m dashboard.terminal_dashboard
```

## Camera Configuration

Edit `config/cameras.yaml` to match your store layout. Coordinates are normalized [0.0, 1.0].

## Docker Troubleshooting

If `docker-compose up` fails with "Docker daemon not running":
1. Install Docker Desktop: https://www.docker.com/products/docker-desktop
2. Start Docker Desktop and wait for the engine to turn green
3. Rerun `docker-compose up --build`
