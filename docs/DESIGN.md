# Store Intelligence — System Design

## Architecture Overview

The Store Intelligence system converts raw CCTV footage into actionable retail analytics through four stages: Detection, Event Streaming, Intelligence API, and Live Dashboard.

**Detection Layer** (`pipeline/`): YOLOv8n detects people at 1280x720 resolution for speed. A custom SimpleTracker handles bounding-box association across frames, while a MobileNetV3-small Deep Re-ID extractor (576-dim embeddings) matches visitors across camera angles and re-entries. Staff exclusion uses an HSV-based black-uniform classifier with texture-variance filtering to avoid false positives from dark clothing. Events are emitted in JSONL format.

**Event Stream** (`pipeline/emit.py`): Structured events follow a strict schema (ENTRY, EXIT, REENTRY, ZONE_ENTER, ZONE_EXIT, ZONE_DWELL, BILLING_QUEUE_JOIN, BILLING_QUEUE_ABANDON). Each event carries a globally unique `event_id`, per-session `visitor_id`, normalized zone coordinates, and detection confidence. The stream is file-backed (JSONL) so the pipeline can run offline and replay into the API later.

**Intelligence API** (`app/`): FastAPI with async SQLAlchemy + aiosqlite. The ingestion endpoint deduplicates by `event_id` and maintains session state in a `VisitorSessionRecord` table. Real-time metrics (conversion rate, dwell time, queue depth) compute over a 90-day rolling window. The funnel endpoint enforces monotonic drop-off by capping each stage to the previous count. Anomaly detection compares today's conversion rate against a 7-day baseline and flags dead zones with no visits in 30 minutes.

**Live Dashboard** (`dashboard/`): A terminal dashboard polls the API every 2 seconds using `rich`, while `live_replay.py` simulates real-time event injection. A video overlay pipeline (`video_overlay.py`) renders bounding boxes, zone polygons, and staff labels for debugging.

## AI-Assisted Decisions

1. **Re-ID architecture**: An LLM suggested OSNet for person re-identification. I overrode this because OSNet requires torchreid and complex environment setup. I chose MobileNetV3-small (from torchvision) for 576-dim embeddings instead — it is dependency-light, runs on CPU, and gives sufficient accuracy for store re-entry scenarios within a 30-minute window.

2. **Staff detection strategy**: The LLM proposed using a VLM (GPT-4V / Gemini) for uniform classification frame-by-frame. I rejected this due to latency and API cost. I implemented an HSV black-pixel ratio + texture-std heuristic with a hard-lock per track ID. This is deterministic, runs at 30fps on CPU, and matches the evaluation rubric's emphasis on functional correctness over model complexity.

3. **Database choice**: AI suggested PostgreSQL for production readiness. I agreed it is better long-term, but chose SQLite + aiosqlite for this challenge because the acceptance gate requires `docker compose up` with zero manual setup. SQLite requires no containerized database service, keeping the compose file minimal and the evaluation frictionless.