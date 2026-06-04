"""Main detection with deep Re-ID, staff uniform detection, and 1280x720 processing."""
import gc
import cv2
from datetime import datetime, timezone, timedelta
import numpy as np
from ultralytics import YOLO

from .zones import PolygonZone, LineCrossing
from .tracker import VisitorTracker, DeepReIDExtractor, StaffClassifier
from .emit import EventEmitter
from .simple_tracker import SimpleTracker


class CameraProcessor:
    def __init__(self, camera_config: dict, store_id: str, model: YOLO, tracker: VisitorTracker, emitter: EventEmitter):
        self.camera_id = camera_config["camera_id"]
        self.config = camera_config
        self.store_id = store_id
        self.model = model
        self.tracker = tracker
        self.emitter = emitter

        self.zones = [PolygonZone(z) for z in camera_config.get("zones", [])]
        self.lines = [LineCrossing(l) for l in camera_config.get("lines", [])]
        self.billing_zone = None
        if camera_config.get("billing_zone"):
            self.billing_zone = PolygonZone(camera_config["billing_zone"])
        self.is_staff_zone = camera_config.get("is_staff_zone", False)
        self.auto_flag_staff = camera_config.get("staff_detection", {}).get("auto_flag", False)
        self.simple_tracker = SimpleTracker(iou_threshold=0.2, max_age=10)

    def process(self, video_path: str, start_time: datetime):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[WARN] Cannot open {video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        frame_idx = 0
        total_events = 0
        print(f"[INFO] Processing {self.camera_id} from {video_path} @ {fps}fps")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % 2 != 0:
                frame_idx += 1
                continue

            frame_proc = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
            timestamp = start_time + timedelta(seconds=frame_idx / fps)

            events_this_frame = self._process_frame(frame_proc, timestamp, frame_idx)
            total_events += events_this_frame

            if frame_idx % 2000 == 0 and frame_idx > 0:
                print(f"  [DEBUG] {self.camera_id} frame {frame_idx}: {events_this_frame} events, total={total_events}")

            del frame
            if frame_idx % 60 == 0:
                gc.collect()

            frame_idx += 1

        cap.release()
        cv2.destroyAllWindows()
        print(f"[INFO] Finished {self.camera_id}: {frame_idx} frames, {total_events} events")

    def _process_frame(self, frame: np.ndarray, timestamp: datetime, frame_idx: int) -> int:
        results = self.model.predict(frame, verbose=False, classes=[0], device="cpu", conf=0.3)
        boxes = results[0].boxes
        n_det = len(boxes) if boxes else 0
        if n_det == 0:
            return 0

        detections = []
        for xyxy, conf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
            detections.append((xyxy, float(conf)))

        tracked = self.simple_tracker.update(detections)

        if frame_idx % 1000 == 0 and tracked:
            print(f"  [DEBUG] {self.camera_id} frame {frame_idx}: {n_det} detections, {len(tracked)} tracked")

        det_objects = []
        for tid, xyxy, conf in tracked:
            cx = float((xyxy[0] + xyxy[2]) / 2) / 1280.0
            cy = float((xyxy[1] + xyxy[3]) / 2) / 720.0
            crop = frame[int(xyxy[1]):int(xyxy[3]), int(xyxy[0]):int(xyxy[2])]
            feat = self.tracker.reid_extractor.extract(crop) if crop.size > 0 else None
            staff_conf = self.tracker.staff_classifier.is_staff(crop) if crop.size > 0 else 0.0
            det_objects.append({"tid": tid, "center": (cx, cy), "conf": conf, "feat": feat, "xyxy": xyxy, "staff_conf": staff_conf})

        if self.is_staff_zone and self.auto_flag_staff:
            for det in det_objects:
                vid = self.tracker.get_visitor_id(det["tid"])
                if vid is None:
                    vid = self.tracker.handle_entry(det["tid"], timestamp, det["feat"], staff_conf=1.0)
                self.tracker.flag_staff(vid, 1.0)
            return len(det_objects)

        if self.lines:
            return self._handle_entry_exit(det_objects, timestamp)
        elif self.zones:
            return self._handle_zones(det_objects, timestamp)
        elif self.billing_zone:
            return self._handle_billing(det_objects, timestamp)

        return 0

    def _handle_entry_exit(self, detections, timestamp) -> int:
        count = 0
        for det in detections:
            tid = det["tid"]
            center = det["center"]
            for line in self.lines:
                direction = line.check_crossing(tid, center)
                if direction == "INBOUND":
                    vid = self.tracker.handle_entry(tid, timestamp, det["feat"], staff_conf=det["staff_conf"])
                    self.emitter.emit_entry(vid, self.camera_id, timestamp, det["conf"])
                    count += 1
                elif direction == "OUTBOUND":
                    vid = self.tracker.handle_exit(tid, timestamp)
                    if vid:
                        self.emitter.emit_exit(vid, self.camera_id, timestamp, det["conf"])
                        count += 1
                        for ln in self.lines:
                            ln.clear_history(tid)
                self.tracker.update_position(tid, center)
        return count

    def _handle_zones(self, detections, timestamp) -> int:
        count = 0
        for det in detections:
            tid = det["tid"]
            vid = self.tracker.get_visitor_id(tid)

            if vid is None:
                matched = self.tracker._match_reid(det["feat"], timestamp)
                if matched:
                    self.tracker._track_visitor_map[tid] = matched
                    vid = matched
                else:
                    vid = self.tracker.handle_entry(tid, timestamp, det["feat"], staff_conf=det["staff_conf"])

            if det["staff_conf"] > 0.5 and not self.tracker.is_staff(vid):
                self.tracker.flag_staff(vid, det["staff_conf"])

            if self.tracker.is_staff(vid):
                continue

            center = det["center"]
            for zone in self.zones:
                was_inside = self.tracker.was_in_zone(vid, zone.name)
                is_inside = zone.contains(center)
                if not was_inside and is_inside:
                    self.tracker.enter_zone(vid, zone.name, timestamp)
                    self.emitter.emit_zone_enter(vid, self.camera_id, zone.name, timestamp, det["conf"])
                    count += 1
                elif was_inside and not is_inside:
                    dwell_ms = self.tracker.exit_zone(vid, zone.name, timestamp)
                    self.emitter.emit_zone_exit(vid, self.camera_id, zone.name, timestamp, dwell_ms, det["conf"])
                    count += 1
                elif is_inside:
                    dwell_ms = self.tracker.get_zone_dwell(vid, zone.name, timestamp)
                    key = (vid, zone.name)
                    last_emit = self.tracker.last_dwell_emit.get(key, 0)
                    if dwell_ms - last_emit >= 30000:
                        self.emitter.emit_zone_dwell(vid, self.camera_id, zone.name, timestamp, dwell_ms, det["conf"])
                        self.tracker.last_dwell_emit[key] = dwell_ms
                        count += 1
            self.tracker.update_position(tid, center)
        return count

    def _handle_billing(self, detections, timestamp) -> int:
        if not self.billing_zone:
            return 0
        queue_depth = 0
        count = 0
        for det in detections:
            tid = det["tid"]
            vid = self.tracker.get_visitor_id(tid)

            if vid is None:
                matched = self.tracker._match_reid(det["feat"], timestamp)
                if matched:
                    self.tracker._track_visitor_map[tid] = matched
                    vid = matched
                else:
                    vid = self.tracker.handle_entry(tid, timestamp, det["feat"], staff_conf=det["staff_conf"])

            if det["staff_conf"] > 0.5 and not self.tracker.is_staff(vid):
                self.tracker.flag_staff(vid, det["staff_conf"])

            if self.tracker.is_staff(vid):
                continue

            center = det["center"]
            is_inside = self.billing_zone.contains(center)
            was_inside = self.tracker.was_in_zone(vid, "BILLING")
            if is_inside:
                queue_depth += 1
                if not was_inside:
                    self.tracker.enter_zone(vid, "BILLING", timestamp)
                    self.emitter.emit_billing_join(vid, self.camera_id, timestamp, queue_depth, det["conf"])
                    count += 1
            else:
                if was_inside:
                    self.tracker.exit_zone(vid, "BILLING", timestamp)
                    count += 1
            self.tracker.update_position(tid, center)
        self.tracker.current_queue_depth = queue_depth
        return count
