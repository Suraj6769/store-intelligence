"""Simple IOU-based tracker with aging - keeps tracks alive across missed frames."""
import numpy as np
from typing import Dict, List, Tuple


def iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    boxBArea = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)


class SimpleTracker:
    def __init__(self, iou_threshold: float = 0.2, max_age: int = 10):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.next_id = 1
        self.tracks: Dict[int, dict] = {}

    def update(self, detections: List[Tuple[np.ndarray, float]]) -> List[Tuple[int, np.ndarray, float]]:
        new_tracks = {}
        matched_detections = set()

        for tid, track in self.tracks.items():
            best_iou = self.iou_threshold
            best_det = None
            best_idx = -1

            for idx, (bbox, conf) in enumerate(detections):
                if idx in matched_detections:
                    continue
                score = iou(track["bbox"], bbox)
                if score > best_iou:
                    best_iou = score
                    best_det = (bbox, conf)
                    best_idx = idx

            if best_det is not None:
                matched_detections.add(best_idx)
                new_tracks[tid] = {"bbox": best_det[0], "conf": best_det[1], "age": 0}
            else:
                if track["age"] < self.max_age:
                    new_tracks[tid] = {"bbox": track["bbox"], "conf": track["conf"], "age": track["age"] + 1}

        for idx, (bbox, conf) in enumerate(detections):
            if idx not in matched_detections:
                new_tracks[self.next_id] = {"bbox": bbox, "conf": conf, "age": 0}
                self.next_id += 1

        self.tracks = new_tracks
        return [(tid, t["bbox"], t["conf"]) for tid, t in self.tracks.items() if t["age"] == 0]
