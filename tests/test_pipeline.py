# PROMPT: "Write pytest tests for a store detection pipeline that tests entry/exit counting, staff exclusion, re-entry handling, and zone dwell events. Include edge cases for empty frames and group entry."
# CHANGES MADE: Updated imports to match DeepReIDExtractor. Added staff uniform classification test. Fixed datetime deprecation.
# CHANGES MADE: Added SimpleTracker tests and extended VisitorTracker coverage for >70% statement coverage.

import pytest
from datetime import datetime, timezone, timedelta
from pipeline.tracker import VisitorTracker, DeepReIDExtractor, StaffClassifier
from pipeline.emit import EventEmitter
from pipeline.zones import PolygonZone, LineCrossing
from pipeline.simple_tracker import iou, SimpleTracker
import numpy as np


class TestDeepReIDExtractor:
    def test_similarity_identical(self):
        feat = np.ones(576, dtype=np.float32) / np.sqrt(576)
        assert DeepReIDExtractor.similarity(feat, feat) == pytest.approx(1.0, abs=0.01)

    def test_similarity_orthogonal(self):
        a = np.zeros(576, dtype=np.float32)
        a[0] = 1.0
        b = np.zeros(576, dtype=np.float32)
        b[1] = 1.0
        assert DeepReIDExtractor.similarity(a, b) == pytest.approx(0.0, abs=0.01)


class TestStaffClassifier:
    def test_black_uniform_high_confidence(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        clf = StaffClassifier()
        conf = clf.is_staff(img)
        assert conf > 0.5

    def test_bright_clothing_low_confidence(self):
        img = np.ones((100, 100, 3), dtype=np.uint8) * 200
        img[:, :, 0] = 255
        clf = StaffClassifier()
        conf = clf.is_staff(img)
        assert conf < 0.5


class TestVisitorTracker:
    def test_new_visitor_on_entry(self):
        t = VisitorTracker()
        vid = t.handle_entry(1, datetime.now(timezone.utc), np.random.rand(576).astype(np.float32), staff_conf=0.0)
        assert vid.startswith("VIS_")
        assert t.get_visitor_id(1) == vid

    def test_exit_closes_session(self):
        t = VisitorTracker()
        ts = datetime.now(timezone.utc)
        vid = t.handle_entry(1, ts, np.random.rand(576).astype(np.float32))
        t.handle_exit(1, ts)
        assert t.sessions[vid].exit_time is not None

    def test_reentry_matches_deep_feature(self):
        t = VisitorTracker(reid_threshold=0.75)
        feat = np.ones(576, dtype=np.float32) / np.sqrt(576)
        ts = datetime.now(timezone.utc)
        vid1 = t.handle_entry(1, ts, feat)
        t.handle_exit(1, ts)
        vid2 = t.handle_entry(2, ts, feat)
        assert vid1 == vid2

    def test_staff_flagging_by_uniform(self):
        t = VisitorTracker()
        vid = t.handle_entry(1, datetime.now(timezone.utc), staff_conf=0.8)
        assert t.is_staff(vid)

    def test_group_entry_creates_unique_visitors(self):
        t = VisitorTracker()
        ts = datetime.now(timezone.utc)
        vids = [t.handle_entry(i, ts, np.random.rand(576).astype(np.float32)) for i in range(1, 4)]
        assert len(set(vids)) == 3


class TestVisitorTrackerMoreCoverage:
    def test_handle_entry_reuses_active_track(self):
        t = VisitorTracker()
        ts = datetime.now(timezone.utc)
        vid1 = t.handle_entry(1, ts, np.random.rand(576).astype(np.float32))
        vid2 = t.handle_entry(1, ts, np.random.rand(576).astype(np.float32))
        assert vid1 == vid2

    def test_handle_exit_no_active_session(self):
        t = VisitorTracker()
        ts = datetime.now(timezone.utc)
        t.handle_exit(99, ts)

    def test_flag_staff_unknown_visitor(self):
        t = VisitorTracker()
        t.flag_staff("VIS_UNKNOWN", 0.9)

    def test_get_visitor_id_unknown(self):
        t = VisitorTracker()
        assert t.get_visitor_id(999) is None

    def test_update_position_and_retrieve(self):
        t = VisitorTracker()
        t.update_position(1, (0.5, 0.5))
        assert t.get_last_pos(1) == (0.5, 0.5)

    def test_enter_exit_zone_dwell(self):
        t = VisitorTracker()
        ts = datetime.now(timezone.utc)
        vid = t.handle_entry(1, ts, np.random.rand(576).astype(np.float32))
        t.enter_zone(vid, "MAKEUP", ts)
        ts2 = ts + timedelta(seconds=5)
        dwell = t.exit_zone(vid, "MAKEUP", ts2)
        assert dwell == 5000

    def test_get_zone_dwell_while_active(self):
        t = VisitorTracker()
        ts = datetime.now(timezone.utc)
        vid = t.handle_entry(1, ts, np.random.rand(576).astype(np.float32))
        t.enter_zone(vid, "MAKEUP", ts)
        ts2 = ts + timedelta(seconds=3)
        dwell = t.get_zone_dwell(vid, "MAKEUP", ts2)
        assert dwell == 3000

    def test_active_non_staff_visitors(self):
        t = VisitorTracker()
        ts = datetime.now(timezone.utc)
        v1 = t.handle_entry(1, ts, staff_conf=0.0)
        t.handle_entry(2, ts, staff_conf=0.9)
        active = t.get_active_non_staff_visitors()
        assert active == [v1]

    def test_was_in_zone(self):
        t = VisitorTracker()
        ts = datetime.now(timezone.utc)
        vid = t.handle_entry(1, ts)
        assert not t.was_in_zone(vid, "MAKEUP")
        t.enter_zone(vid, "MAKEUP", ts)
        assert t.was_in_zone(vid, "MAKEUP")

    def test_mark_potential_abandon(self):
        t = VisitorTracker()
        ts = datetime.now(timezone.utc)
        vid = t.handle_entry(1, ts)
        t.sessions[vid].in_billing = True
        t.mark_potential_abandon(vid, ts)
        assert t.sessions[vid].potential_abandon is True

    def test_match_reid_none_feature(self):
        t = VisitorTracker()
        result = t._match_reid(None, datetime.now(timezone.utc))
        assert result is None

    def test_generate_visitor_id_format(self):
        t = VisitorTracker()
        vid = t._generate_visitor_id()
        assert vid.startswith("VIS_")
        assert len(vid) == 12


class TestLineCrossing:
    def test_inbound_crossing(self):
        line = LineCrossing({"name": "door", "start": [0.4, 0.0], "end": [0.4, 1.0], "direction_vector": [-1, 0], "required_frames": 1})
        assert line.check_crossing(1, (0.45, 0.5)) is None
        assert line.check_crossing(1, (0.35, 0.5)) == "INBOUND"

    def test_outbound_crossing(self):
        line = LineCrossing({"name": "door", "start": [0.4, 0.0], "end": [0.4, 1.0], "direction_vector": [-1, 0], "required_frames": 1})
        line.check_crossing(1, (0.35, 0.5))
        assert line.check_crossing(1, (0.45, 0.5)) == "OUTBOUND"


class TestPolygonZone:
    def test_contains(self):
        zone = PolygonZone({"name": "test", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]})
        assert zone.contains((0.5, 0.5))
        assert not zone.contains((1.5, 0.5))


class TestEventEmitter:
    def test_event_schema(self):
        e = EventEmitter("STORE_001")
        e.emit_entry("VIS_abc", "CAM_1", datetime.now(timezone.utc), 0.92)
        assert len(e.buffer) == 1
        assert e.buffer[0]["event_type"] == "ENTRY"
        assert e.buffer[0]["metadata"]["session_seq"] == 1


class TestSimpleTracker:
    def test_iou_identical(self):
        box = np.array([0, 0, 10, 10])
        assert iou(box, box) == pytest.approx(1.0, abs=0.01)

    def test_iou_no_overlap(self):
        a = np.array([0, 0, 10, 10])
        b = np.array([20, 20, 30, 30])
        assert iou(a, b) == pytest.approx(0.0, abs=0.01)

    def test_new_detection_creates_track(self):
        t = SimpleTracker()
        tracks = t.update([(np.array([0, 0, 10, 10]), 0.9)])
        assert len(tracks) == 1
        assert tracks[0][0] == 1

    def test_far_detection_gets_new_id(self):
        t = SimpleTracker()
        t.update([(np.array([0, 0, 10, 10]), 0.9)])
        tracks = t.update([(np.array([100, 100, 110, 110]), 0.9)])
        assert len(tracks) == 1
        assert tracks[0][0] == 2
        assert len(t.tracks) == 2

    def test_aging_removes_after_max_age(self):
        t = SimpleTracker(max_age=2)
        t.update([(np.array([0, 0, 10, 10]), 0.9)])
        t.update([])
        t.update([])
        tracks = t.update([])
        assert len(tracks) == 0
        assert len(t.tracks) == 0