# PROMPT: "Write minimal import and init tests for CameraProcessor to cover detect.py statements."
# CHANGES MADE: Added import test and mock-based processor init.

import pytest
import numpy as np
from datetime import datetime, timezone
from unittest.mock import MagicMock

from pipeline.detect import CameraProcessor
from pipeline.tracker import VisitorTracker
from pipeline.emit import EventEmitter


@pytest.fixture
def processor():
    cfg = {
        "camera_id": "CAM_TEST",
        "zones": [{"name": "MAKEUP", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
        "lines": [],
        "billing_zone": {"name": "BILLING", "polygon": [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]},
        "is_staff_zone": False,
        "staff_detection": {"auto_flag": False}
    }
    model = MagicMock()
    tracker = VisitorTracker()
    emitter = EventEmitter("STORE_T1")
    return CameraProcessor(cfg, "STORE_T1", model, tracker, emitter)


class TestCameraProcessorInit:
    def test_init_sets_zones(self, processor):
        assert processor.camera_id == "CAM_TEST"
        assert len(processor.zones) == 1

    def test_process_frame_no_detections(self, processor):
        results_mock = MagicMock()
        results_mock.boxes = None
        processor.model.predict.return_value = [results_mock]

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        count = processor._process_frame(frame, datetime.now(timezone.utc), 0)
        assert count == 0