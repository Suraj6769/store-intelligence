"""Visitor tracking, Deep Re-ID (MobileNetV3), and black uniform staff detection."""
import uuid
from datetime import datetime, timezone, timedelta
from typing import Dict, Optional, Tuple, List
import numpy as np
import cv2
import torch
import torchvision.transforms as T
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class StaffClassifier:
    """Detects staff by black uniform color + low texture variation."""
    def __init__(self, black_threshold: float = 0.45):
        self.black_threshold = black_threshold

    def is_staff(self, crop: np.ndarray) -> float:
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        dark_mask = (hsv[:, :, 2] < 70) & (hsv[:, :, 1] < 100)
        black_ratio = np.mean(dark_mask)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        texture_std = np.std(gray)
        if black_ratio > self.black_threshold and texture_std < 45:
            return float(black_ratio)
        return 0.0


class DeepReIDExtractor:
    """MobileNetV3-small backbone for 576-dim appearance embeddings."""
    def __init__(self):
        self.model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.model.classifier = torch.nn.Identity()
        self.model.eval()
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((128, 64)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract(self, crop: np.ndarray) -> np.ndarray:
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return np.zeros(576, dtype=np.float32)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0)
        with torch.no_grad():
            feat = self.model(tensor).squeeze().numpy()
        feat = feat / (np.linalg.norm(feat) + 1e-9)
        return feat.astype(np.float32)

    @staticmethod
    def similarity(feat1: np.ndarray, feat2: np.ndarray) -> float:
        return float(np.dot(feat1, feat2))


class VisitorSession:
    def __init__(self, visitor_id: str, entry_time: datetime, feature: Optional[np.ndarray] = None):
        self.visitor_id = visitor_id
        self.entry_time = entry_time
        self.exit_time: Optional[datetime] = None
        self.feature = feature
        self.is_staff = False
        self.staff_confidence = 0.0
        self.zones: Dict[str, dict] = {}
        self.session_seq = 0
        self.in_billing = False
        self.billing_entered_at: Optional[datetime] = None
        self.potential_abandon = False

    def next_seq(self) -> int:
        self.session_seq += 1
        return self.session_seq


class VisitorTracker:
    def __init__(self, reid_threshold: float = 0.75, reid_window_sec: int = 1800):
        self.sessions: Dict[str, VisitorSession] = {}
        self.active_sessions: Dict[int, str] = {}
        self.exited_sessions: List[VisitorSession] = []
        self.reid_threshold = reid_threshold
        self.reid_window_sec = reid_window_sec
        self._track_visitor_map: Dict[int, str] = {}
        self._positions: Dict[int, Tuple[float, float]] = {}
        self.current_queue_depth = 0
        self.last_dwell_emit: Dict[Tuple[str, str], int] = {}
        self.reid_extractor = DeepReIDExtractor()
        self.staff_classifier = StaffClassifier()

    def _generate_visitor_id(self) -> str:
        return f"VIS_{uuid.uuid4().hex[:8]}"

    def _match_reid(self, feature: np.ndarray, current_time: datetime) -> Optional[str]:
        if feature is None:
            return None
        best_match = None
        best_score = 0.0
        cutoff = current_time - timedelta(seconds=self.reid_window_sec)
        for sess in self.exited_sessions:
            if sess.exit_time and sess.exit_time < cutoff:
                continue
            if sess.feature is None:
                continue
            score = DeepReIDExtractor.similarity(feature, sess.feature)
            if score > best_score and score >= self.reid_threshold:
                best_score = score
                best_match = sess.visitor_id
        return best_match

    def handle_entry(self, track_id: int, timestamp: datetime, feature: Optional[np.ndarray] = None, staff_conf: float = 0.0) -> str:
        if track_id in self._track_visitor_map:
            visitor_id = self._track_visitor_map[track_id]
            if visitor_id in self.sessions and self.sessions[visitor_id].exit_time is not None:
                self.sessions[visitor_id].exit_time = None
                self.active_sessions[track_id] = visitor_id
                return visitor_id
            self.active_sessions[track_id] = visitor_id
            return visitor_id
        matched_id = self._match_reid(feature, timestamp)
        if matched_id and matched_id in self.sessions:
            self._track_visitor_map[track_id] = matched_id
            self.active_sessions[track_id] = matched_id
            self.sessions[matched_id].exit_time = None
            return matched_id
        visitor_id = self._generate_visitor_id()
        session = VisitorSession(visitor_id, timestamp, feature)
        session.is_staff = staff_conf > 0.5
        session.staff_confidence = staff_conf
        self.sessions[visitor_id] = session
        self._track_visitor_map[track_id] = visitor_id
        self.active_sessions[track_id] = visitor_id
        return visitor_id

    def handle_exit(self, track_id: int, timestamp: datetime) -> Optional[str]:
        visitor_id = self.active_sessions.pop(track_id, None)
        if visitor_id and visitor_id in self.sessions:
            session = self.sessions[visitor_id]
            session.exit_time = timestamp
            for zone_name, state in list(session.zones.items()):
                if state.get("active", False):
                    state["active"] = False
                    state["dwell_ms"] = int((timestamp - state["entered_at"]).total_seconds() * 1000)
            self.exited_sessions.append(session)
        self._positions.pop(track_id, None)
        return visitor_id

    def flag_staff(self, visitor_id: str, confidence: float = 1.0):
        if visitor_id in self.sessions:
            self.sessions[visitor_id].is_staff = True
            self.sessions[visitor_id].staff_confidence = confidence

    def is_staff(self, visitor_id: str) -> bool:
        return self.sessions.get(visitor_id, VisitorSession("", datetime.now(timezone.utc))).is_staff

    def get_visitor_id(self, track_id: int) -> Optional[str]:
        return self._track_visitor_map.get(track_id)

    def update_position(self, track_id: int, pos: Tuple[float, float]):
        self._positions[track_id] = pos

    def get_last_pos(self, track_id: int) -> Optional[Tuple[float, float]]:
        return self._positions.get(track_id)

    def was_in_zone(self, visitor_id: str, zone_name: str) -> bool:
        sess = self.sessions.get(visitor_id)
        if not sess:
            return False
        return sess.zones.get(zone_name, {}).get("active", False)

    def enter_zone(self, visitor_id: str, zone_name: str, timestamp: datetime):
        sess = self.sessions.get(visitor_id)
        if sess:
            if not sess.zones.get(zone_name, {}).get("active", False):
                sess.zones[zone_name] = {"active": True, "entered_at": timestamp, "dwell_ms": 0}

    def exit_zone(self, visitor_id: str, zone_name: str, timestamp: datetime) -> int:
        sess = self.sessions.get(visitor_id)
        if not sess:
            return 0
        state = sess.zones.get(zone_name)
        if not state:
            return 0
        state["active"] = False
        raw_dwell = int((timestamp - state["entered_at"]).total_seconds() * 1000)
        dwell_ms = max(0, raw_dwell)
        state["dwell_ms"] = dwell_ms
        return dwell_ms

    def get_zone_dwell(self, visitor_id: str, zone_name: str, timestamp: datetime) -> int:
        sess = self.sessions.get(visitor_id)
        if not sess:
            return 0
        state = sess.zones.get(zone_name)
        if not state:
            return 0
        raw_dwell = int((timestamp - state["entered_at"]).total_seconds() * 1000)
        return max(0, raw_dwell)

    def mark_potential_abandon(self, visitor_id: str, timestamp: datetime):
        sess = self.sessions.get(visitor_id)
        if sess and sess.in_billing:
            sess.potential_abandon = True

    def get_active_non_staff_visitors(self) -> List[str]:
        return [vid for vid, sess in self.sessions.items() if sess.exit_time is None and not sess.is_staff]
