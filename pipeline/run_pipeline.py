"""CLI entrypoint - processes ENTRY camera first, then floor, then billing, then staff."""
import argparse
import yaml
from datetime import datetime, timezone
from pathlib import Path
from ultralytics import YOLO

from .detect import CameraProcessor
from .tracker import VisitorTracker
from .emit import EventEmitter


def main():
    parser = argparse.ArgumentParser(description="Store Intelligence Detection Pipeline")
    parser.add_argument("--config", required=True, help="Path to cameras.yaml")
    parser.add_argument("--clips", required=True, help="Directory containing video clips")
    parser.add_argument("--output", required=True, help="Directory to write events.jsonl")
    parser.add_argument("--store-id", default="STORE_BLR_002")
    parser.add_argument("--start-time", default=None, help="ISO start time (e.g., 2026-04-10T10:00:00)")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model weights")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    clips_dir = Path(args.clips)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = datetime.fromisoformat(args.start_time.replace("Z", "+00:00")) if args.start_time else datetime.now(timezone.utc)

    print("[INFO] Loading YOLOv8n model...")
    model = YOLO(args.model)

    tracker = VisitorTracker()
    emitter = EventEmitter(args.store_id, output_path=output_dir / "store_events.jsonl")

    camera_keys = list(cfg["cameras"].keys())
    priority_order = ["cam3", "cam1", "cam2", "cam5", "cam4"]
    ordered_keys = [k for k in priority_order if k in camera_keys] + [k for k in camera_keys if k not in priority_order]

    for cam_key in ordered_keys:
        cam_cfg = cfg["cameras"][cam_key]
        cam_cfg["camera_id"] = cam_cfg.get("camera_id", cam_key.upper())

        video_file = None
        for ext in [".mp4", ".avi", ".mkv", ".mov"]:
            candidates = list(clips_dir.glob(f"*{cam_key}*{ext}")) + list(clips_dir.glob(f"*{cam_cfg['camera_id']}*{ext}"))
            if candidates:
                video_file = candidates[0]
                break

        if not video_file:
            print(f"[WARN] No video found for {cam_key}, skipping.")
            continue

        print(f"[INFO] Starting camera {cam_key} ({cam_cfg['camera_id']})...")
        processor = CameraProcessor(cam_cfg, args.store_id, model, tracker, emitter)
        processor.process(str(video_file), start_time)
        print(f"[INFO] Completed camera {cam_key}.")

    emitter.flush()
    print(f"[DONE] All events written to {emitter.output_path}")


if __name__ == "__main__":
    main()
