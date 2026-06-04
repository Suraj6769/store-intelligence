# Engineering Choices

## 1. Detection Model: YOLOv8n vs RT-DETR vs YOLOv9

**Options considered:**
- YOLOv8n (nano): Fastest, smallest, widely documented.
- RT-DETR: Better accuracy on occlusions, but slower on CPU.
- YOLOv9: State-of-the-art accuracy, heavier weights, longer inference.

**AI suggestion:** The LLM recommended YOLOv8n for speed and ease of integration with Ultralytics' built-in ByteTrack tracker. It also noted that RT-DETR would be overkill for a 20-minute retail clip evaluated on CPU.

**My choice:** YOLOv8n.

**Reasoning:** The evaluation rubric weights functional correctness and engineering judgment over model complexity. YOLOv8n runs at &gt;30fps on CPU at 1280x720, which lets the pipeline process clips quickly during the reviewer's 2-minute inspection window. I also needed the Ultralytics `.track()` API for persistent track IDs in the video overlay bonus. The accuracy trade-off is acceptable because the rubric explicitly states: "What we evaluate is how you handle uncertainty, confidence thresholds, and edge cases — not a perfect detection rate."

## 2. Event Schema: JSONL file vs Kafka stream vs gRPC

**Options considered:**
- Kafka stream: Real-time, but requires Zookeeper + Broker containers.
- gRPC: Binary-efficient, but adds proto compilation and client stubs.
- JSONL file: Simple, human-readable, replayable.

**AI suggestion:** The LLM proposed a Kafka topic for event streaming to look "production-grade."

**My choice:** JSONL file with batch REST ingestion.

**Reasoning:** The acceptance gate requires the reviewer to run `docker compose up` and then `curl` events into the API. A Kafka setup would add container dependencies and networking complexity that could fail on the reviewer's machine. JSONL lets the pipeline run completely offline (useful since CCTV clips are local files), and the `live_replay.py` script can simulate real-time by posting batches with `time.sleep(0.5)`. This satisfies Part E's live dashboard bonus without requiring a streaming infrastructure.

## 3. API Architecture: FastAPI + SQLite async vs Flask + PostgreSQL sync

**Options considered:**
- FastAPI + aiosqlite: Modern async, automatic OpenAPI docs, built-in Pydantic validation.
- Flask + PostgreSQL sync: Simpler mental model, but requires sync DB drivers and manual validation.
- Node.js + Express: Non-Python, would complicate the pipeline integration.

**AI suggestion:** FastAPI was strongly recommended for its native async support and automatic request/response validation via Pydantic models.

**My choice:** FastAPI + SQLAlchemy async + aiosqlite.

**Reasoning:** FastAPI's dependency injection (`Depends(get_db)`) makes testing with `httpx.AsyncClient` trivial, which directly supports the rubric's requirement for &gt;70% test coverage. The async SQLite driver avoids blocking the event loop during ingestion, and the entire stack is pip-installable with no external services. For the 40-store scale mentioned in the problem statement, I would migrate to PostgreSQL + asyncpg, but SQLite is the correct choice for a take-home challenge where the evaluator needs to run `docker compose up` in under 30 seconds.