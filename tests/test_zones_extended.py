# PROMPT: "Write additional zone geometry tests to cover edge cases in LineCrossing and PolygonZone."
# CHANGES MADE: Covered center(), no-cross, wrong-direction, required_frames, and clear_history.

import pytest
from pipeline.zones import PolygonZone, LineCrossing


class TestPolygonZoneExtended:
    def test_center(self):
        zone = PolygonZone({"name": "test", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]})
        cx, cy = zone.center()
        assert cx == 0.5
        assert cy == 0.5

    def test_contains_strictly_inside(self):
        zone = PolygonZone({"name": "test", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]})
        assert zone.contains((0.01, 0.01))
        assert zone.contains((0.99, 0.99))


class TestLineCrossingExtended:
    def test_no_cross_same_side(self):
        line = LineCrossing({"name": "door", "start": [0.4, 0.0], "end": [0.4, 1.0], "direction_vector": [-1, 0], "required_frames": 1})
        line.check_crossing(1, (0.45, 0.5))
        assert line.check_crossing(1, (0.46, 0.6)) is None

    def test_cross_wrong_direction(self):
        line = LineCrossing({"name": "door", "start": [0.4, 0.0], "end": [0.4, 1.0], "direction_vector": [-1, 0], "required_frames": 1})
        line.check_crossing(1, (0.35, 0.5))
        assert line.check_crossing(1, (0.30, 0.6)) is None

    def test_required_frames_blocks_early(self):
        line = LineCrossing({"name": "door", "start": [0.4, 0.0], "end": [0.4, 1.0], "direction_vector": [-1, 0], "required_frames": 3})
        line.check_crossing(1, (0.45, 0.5))
        line.check_crossing(1, (0.45, 0.6))
        assert line.check_crossing(1, (0.35, 0.7)) is None

    def test_clear_history_allows_re_cross(self):
        line = LineCrossing({"name": "door", "start": [0.4, 0.0], "end": [0.4, 1.0], "direction_vector": [-1, 0], "required_frames": 1})
        line.check_crossing(1, (0.45, 0.5))
        line.check_crossing(1, (0.35, 0.5))
        line.clear_history(1)
        assert line.check_crossing(1, (0.45, 0.5)) is None