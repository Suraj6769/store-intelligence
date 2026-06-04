"""Visual overlay with persistent staff tracking per track ID."""
import json
import cv2
import yaml
from pathlib import Path
from datetime import datetime, timezone
from ultralytics import YOLO
import numpy as np
# Removed SimpleTracker as we are now using YOLO's built-in ByteTrack
from pipeline.tracker import VisitorTracker, DeepReIDExtractor, StaffClassifier
from pipeline.zones import PolygonZone, LineCrossing
from pipeline.emit import EventEmitter


def draw_zones(frame, zones, scale_x, scale_y):
    colors = {
        "SKINCARE": (255, 100, 100),
        "MAKEUP": (100, 255, 100),
        "HAIR": (100, 100, 255),
        "BATH_BODY": (255, 255, 100),
        "PERSONAL_CARE": (255, 100, 255),
        "FRAGRANCE": (100, 255, 255),
        "BILLING": (255, 200, 50),
    }
    for zone in zones:
        pts = np.array([
            [(p[0] * scale_x, p[1] * scale_y) for p in zone.raw_points]
        ], dtype=np.int32)
        color = colors.get(zone.name, (200, 200, 200))
        cv2.polylines(frame, [pts], True, color, 2)
        cx, cy = zone.center()
        cx, cy = int(cx * scale_x), int(cy * scale_y)
        cv2.putText(frame, zone.name, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def draw_lines(frame, lines, scale_x, scale_y):
    for line in lines:
        x1, y1 = int(line.line.coords[0][0] * scale_x), int(line.line.coords[0][1] * scale_y)
        x2, y2 = int(line.line.coords[1][0] * scale_x), int(line.line.coords[1][1] * scale_y)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        mid_x, mid_y = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.putText(frame, "ENTRY/EXIT", (mid_x - 40, mid_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def draw_hud(frame, counts, fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    texts = [
        f"Visitors: {counts['visitors']} | Staff: {counts['staff']} | FPS: {fps:.1f}",
        f"Entries: {counts['entries']} | Exits: {counts['exits']} | Billing: {counts['billing']}",
    ]
    for i, text in enumerate(texts):
        cv2.putText(frame, text, (10, 30 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return frame


def get_body_crop(frame, xyxy, margin=0.1):
    """Extract center body crop, ignoring edges where background products appear."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = xyxy

    # Shrink box by margin to focus on body center
    mw = (x2 - x1) * margin
    mh = (y2 - y1) * margin
    x1 = max(0, int(x1 + mw))
    y1 = max(0, int(y1 + mh))
    x2 = min(w, int(x2 - mw))
    y2 = min(h, int(y2 - mh * 2))  # Cut more from bottom (legs/shoes)

    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def process_video(video_path, camera_config, output_path, model_path="yolov8n.pt"):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Cannot open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (orig_w, orig_h))

    model = YOLO(model_path)
    visitor_tracker = VisitorTracker()
    emitter = EventEmitter("STORE_BLR_002")

    zones = [PolygonZone(z) for z in camera_config.get("zones", [])]
    lines = [LineCrossing(l) for l in camera_config.get("lines", [])]
    billing_zone = None
    if camera_config.get("billing_zone"):
        billing_zone = PolygonZone(camera_config["billing_zone"])

    counts = {"visitors": 0, "staff": 0, "entries": 0, "exits": 0, "billing": 0}
    staff_classifier = StaffClassifier(black_threshold=0.35)  # Lower for bright stores

    # Track IDs that have already been counted at billing
    billed_tids = set()

    # Dictionary to permanently lock a track ID as staff once detected
    track_staff_conf: dict[int, bool] = {}

    frame_idx = 0
    print(f"Processing {video_path}... Press 'q' to quit preview.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        small = cv2.resize(frame, (1280, 720))
        scale_x = orig_w / 1280.0
        scale_y = orig_h / 720.0

        # Run YOLO with built-in ByteTrack for persistent IDs
        results = model.track(small, persist=True, tracker="bytetrack.yaml", verbose=False, classes=[0], device="cpu", conf=0.3)
        
        tracked = []
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().numpy()
            
            for box, tid, conf in zip(boxes, track_ids, confs):
                tracked.append((tid, box, conf))

        draw_zones(frame, zones, scale_x, scale_y)
        draw_lines(frame, lines, scale_x, scale_y)
        if billing_zone:
            draw_zones(frame, [billing_zone], scale_x, scale_y)

        for tid, xyxy, conf in tracked:
            x1, y1, x2, y2 = [int(v * scale_x) if i % 2 == 0 else int(v * scale_y) for i, v in enumerate(xyxy)]

            # Extract body crop from original frame
            crop = get_body_crop(frame, (x1, y1, x2, y2))
            if crop is None or crop.size == 0:
                staff_conf = 0.0
            else:
                staff_conf = staff_classifier.is_staff(crop)

            # --- STAFF HARD-LOCK LOGIC ---
            # If they are already known as staff, keep them staff.
            if track_staff_conf.get(tid, False) == True:
                is_staff_track = True
                max_conf = 0.99 
            else:
                # If the black uniform is detected clearly (above 0.35)
                if staff_conf > 0.35:
                    track_staff_conf[tid] = True  # Lock them as staff FOREVER
                    is_staff_track = True
                    max_conf = staff_conf
                else:
                    is_staff_track = False
                    max_conf = staff_conf

            # Register in visitor tracker
            vid = visitor_tracker.get_visitor_id(tid)
            if vid is None:
                feat = visitor_tracker.reid_extractor.extract(crop) if crop is not None and crop.size > 0 else None
                matched = visitor_tracker._match_reid(feat, datetime.now(timezone.utc)) if feat is not None else None
                if matched:
                    visitor_tracker._track_visitor_map[tid] = matched
                    vid = matched
                else:
                    vid = visitor_tracker.handle_entry(tid, datetime.now(timezone.utc), feat, staff_conf=max_conf)
            else:
                if is_staff_track and not visitor_tracker.is_staff(vid):
                    visitor_tracker.flag_staff(vid, max_conf)

            is_staff = visitor_tracker.is_staff(vid)

            # COLOR & LABEL
            if is_staff:
                color = (0, 0, 255)  # Red
                label = f"ID:{tid} STAFF ({max_conf:.2f})"
            else:
                color = (0, 255, 0)  # Green
                label = f"ID:{tid} ({max_conf:.2f})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Line crossing
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            cx_norm, cy_norm = cx / orig_w, cy / orig_h

            for line in lines:
                direction = line.check_crossing(tid, (cx_norm, cy_norm))
                if direction == "INBOUND":
                    counts["entries"] += 1
                    cv2.putText(frame, "ENTRY!", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                elif direction == "OUTBOUND":
                    counts["exits"] += 1
                    cv2.putText(frame, "EXIT!", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

            # Unique Billing Counter
            if billing_zone and billing_zone.contains((cx_norm, cy_norm)):
                if tid not in billed_tids:
                    billed_tids.add(tid)
                    counts["billing"] += 1
                cv2.putText(frame, "BILLING", (x1, y2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 50), 2)

        # Active-Frame Counting Logic
        current_vids = set()
        for tid, _, _ in tracked:
            vid = visitor_tracker.get_visitor_id(tid)
            if vid is not None:
                current_vids.add(vid)

        counts["visitors"] = sum(1 for vid in current_vids if not visitor_tracker.is_staff(vid))
        counts["staff"] = sum(1 for vid in current_vids if visitor_tracker.is_staff(vid))

        frame = draw_hud(frame, counts, fps)
        out.write(frame)
        cv2.imshow("Store Intelligence Overlay", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"[DONE] Output saved to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--config", default="config/cameras.yaml", help="Camera config")
    parser.add_argument("--camera", required=True, help="Camera key in config (e.g., cam1, cam3)")
    parser.add_argument("--output", default="dashboard/output_overlay.mp4", help="Output video path")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    cam_cfg = cfg["cameras"][args.camera]
    cam_cfg["camera_id"] = cam_cfg.get("camera_id", args.camera.upper())

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    process_video(args.video, cam_cfg, args.output)