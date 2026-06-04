"""Simulated real-time event replay for live dashboard demo."""
import json
import time
import httpx
from pathlib import Path

EVENTS_FILE = Path("events/store_events.jsonl")
API_BASE = "http://localhost:8000"
STORE_ID = "STORE_BLR_002"
BATCH_SIZE = 10


def replay():
    if not EVENTS_FILE.exists():
        print(f"ERROR: {EVENTS_FILE} not found. Run pipeline first.")
        return

    events = []
    with open(EVENTS_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[WARN] Skipping malformed line: {line[:80]}")
                continue

    print(f"Loaded {len(events)} events. Starting simulated live replay...")
    print(f"Target: {API_BASE}/events/ingest")
    print("Press Ctrl+C to stop.\n")

    sent = 0
    for i in range(0, len(events), BATCH_SIZE):
        batch = events[i:i + BATCH_SIZE]
        try:
            r = httpx.post(f"{API_BASE}/events/ingest", json={"events": batch}, timeout=5.0)
            sent += r.json().get("ingested", 0)
        except Exception as exc:
            print(f"[WARN] Ingest failed: {exc}")
            continue

        time.sleep(0.5)

        if i % 100 == 0:
            print(f"  Progress: {sent}/{len(events)} events sent...")

    print(f"\n[DONE] Replayed {sent} events.")


if __name__ == "__main__":
    replay()