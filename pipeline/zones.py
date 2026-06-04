"""Zone geometry with door-height restriction and side-history validation."""
from typing import Tuple, Optional
import numpy as np
from shapely.geometry import Point, Polygon, LineString


class PolygonZone:
    def __init__(self, config: dict):
        self.name = config["name"]
        raw = config["polygon"]
        self.polygon = Polygon([(p[0], p[1]) for p in raw])
        self.raw_points = raw

    def contains(self, point: Tuple[float, float]) -> bool:
        return self.polygon.contains(Point(point[0], point[1]))

    def center(self) -> Tuple[float, float]:
        return (float(self.polygon.centroid.x), float(self.polygon.centroid.y))


class LineCrossing:
    def __init__(self, config: dict):
        self.name = config["name"]
        self.line = LineString([
            (config["start"][0], config["start"][1]),
            (config["end"][0], config["end"][1])
        ])
        self.direction = np.array(config.get("direction_vector", [0, 1]), dtype=float)
        self.direction = self.direction / (np.linalg.norm(self.direction) + 1e-9)
        self._history: dict[int, Tuple[float, float]] = {}
        self._crossed: set[int] = set()
        self._side_history: dict[int, list] = {}
        self._required_frames = config.get("required_frames", 2)

    def _get_side(self, point: Tuple[float, float]) -> str:
        px, py = point
        lx1, ly1 = self.line.coords[0]
        lx2, ly2 = self.line.coords[1]
        cross = (lx2 - lx1) * (py - ly1) - (ly2 - ly1) * (px - lx1)
        return "LEFT" if cross > 0 else "RIGHT"

    def check_crossing(self, track_id: int, new_pos: Tuple[float, float]) -> Optional[str]:
        old_pos = self._history.get(track_id)
        self._history[track_id] = new_pos
        new_side = self._get_side(new_pos)
        hist = self._side_history.setdefault(track_id, [])
        hist.append(new_side)
        if len(hist) > 5:
            hist.pop(0)
        if old_pos is None:
            return None
        if track_id in self._crossed:
            return None
        segment = LineString([Point(old_pos), Point(new_pos)])
        if not segment.intersects(self.line):
            return None
        movement = np.array([new_pos[0] - old_pos[0], new_pos[1] - old_pos[1]], dtype=float)
        norm = np.linalg.norm(movement)
        if norm < 1e-9:
            return None
        movement = movement / norm
        dot = np.dot(movement, self.direction)
        old_side = self._get_side(old_pos)
        if dot > 0.1 and old_side == "RIGHT" and new_side == "LEFT":
            if hist.count("RIGHT") >= self._required_frames:
                self._crossed.add(track_id)
                return "INBOUND"
        elif dot < -0.1 and old_side == "LEFT" and new_side == "RIGHT":
            if hist.count("LEFT") >= self._required_frames:
                self._crossed.add(track_id)
                return "OUTBOUND"
        return None

    def clear_history(self, track_id: int):
        self._history.pop(track_id, None)
        self._crossed.discard(track_id)
        self._side_history.pop(track_id, None)
