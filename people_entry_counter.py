r"""
People entry counter for a doorway video.

Pipeline:
1. Detect people with YOLO.
2. Track identities across frames with ByteTrack.
3. Count an entry or exit when a tracked person's foot-point crosses the
   doorway line between the outside side and the inside side.

Install:
    python -m pip install ultralytics opencv-python

Run:
    python people_entry_counter.py --video C:\path\to\entrance.mov --config config.example.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PERSON_CLASS_ID = 0


@dataclass
class TrackState:
    previous_side: float | None = None
    last_side: float | None = None
    last_point: tuple[int, int] | None = None
    last_seen_frame: int = 0
    last_event_frame: int = -10_000
    counted_events: int = 0
    pending_direction: str | None = None
    pending_since_frame: int = 0
    pending_stable_frames: int = 0
    confirmed_zone: str | None = None
    history: list[tuple[int, int]] = field(default_factory=list)


def load_config(path: Path | None, width: int, height: int) -> dict[str, Any]:
    if path:
        with path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {}

    line = cfg.get("door_line")
    if not line:
        line = [[int(width * 0.20), int(height * 0.58)], [int(width * 0.85), int(height * 0.58)]]

    inside_point = cfg.get("inside_point")
    if not inside_point:
        inside_point = [int(width * 0.50), int(height * 0.88)]

    outside_point = cfg.get("outside_point")
    if not outside_point:
        outside_point = [int(width * 0.50), int(height * 0.25)]

    return {
        "door_line": line,
        "inside_point": inside_point,
        "outside_point": outside_point,
        "stabilization_points": cfg.get("stabilization_points", []),
        "stabilization": bool(cfg.get("stabilization", True)),
        "stabilization_mode": cfg.get("stabilization_mode", "orb"),
        "stabilization_radius": int(cfg.get("stabilization_radius", 110)),
        "stabilization_max_features": int(cfg.get("stabilization_max_features", 1200)),
        "stabilization_min_matches": int(cfg.get("stabilization_min_matches", 10)),
        "confidence": float(cfg.get("confidence", 0.35)),
        "min_box_area": int(cfg.get("min_box_area", 900)),
        "max_lost_age": int(cfg.get("max_lost_age", 30)),
        "event_cooldown_frames": int(cfg.get("event_cooldown_frames", 20)),
        "door_roi_margin": int(cfg.get("door_roi_margin", 70)),
        "door_roi_endpoint_margin": int(cfg.get("door_roi_endpoint_margin", 35)),
        "confirmation_frames": int(cfg.get("confirmation_frames", 4)),
        "confirmation_distance": int(cfg.get("confirmation_distance", 35)),
        "confirmation_timeout_frames": int(cfg.get("confirmation_timeout_frames", 45)),
        "trail_length": int(cfg.get("trail_length", 18)),
    }


def signed_side(point: tuple[int, int], line: list[list[int]]) -> float:
    (x1, y1), (x2, y2) = line
    px, py = point
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def signed_distance(point: tuple[int, int], line: list[list[int]]) -> float:
    (x1, y1), (x2, y2) = line
    length = math.hypot(x2 - x1, y2 - y1)
    return signed_side(point, line) / length if length else 0.0


def line_projection(point: tuple[int, int], line: list[list[int]]) -> float:
    (x1, y1), (x2, y2) = line
    px, py = point
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    return ((px - x1) * dx + (py - y1) * dy) / length_sq if length_sq else 0.0


def is_in_door_corridor(point: tuple[int, int], line: list[list[int]], margin: int, endpoint_margin: int) -> bool:
    (x1, y1), (x2, y2) = line
    length = math.hypot(x2 - x1, y2 - y1)
    if not length:
        return False
    endpoint_fraction = endpoint_margin / length
    projection = line_projection(point, line)
    return -endpoint_fraction <= projection <= 1 + endpoint_fraction and abs(signed_distance(point, line)) <= margin


def corridor_polygon(line: list[list[int]], margin: int, endpoint_margin: int) -> list[tuple[int, int]]:
    (x1, y1), (x2, y2) = line
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if not length:
        return []
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    return [
        (int(x1 - ux * endpoint_margin + nx * margin), int(y1 - uy * endpoint_margin + ny * margin)),
        (int(x2 + ux * endpoint_margin + nx * margin), int(y2 + uy * endpoint_margin + ny * margin)),
        (int(x2 + ux * endpoint_margin - nx * margin), int(y2 + uy * endpoint_margin - ny * margin)),
        (int(x1 - ux * endpoint_margin - nx * margin), int(y1 - uy * endpoint_margin - ny * margin)),
    ]


def transform_points(points: list[list[int]], matrix: np.ndarray) -> list[list[int]]:
    pts = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    transformed = cv2.transform(pts, matrix).reshape(-1, 2)
    return [[int(round(x)), int(round(y))] for x, y in transformed]


def transformed_config(base_cfg: dict[str, Any], matrix: np.ndarray | None) -> dict[str, Any]:
    if matrix is None:
        return base_cfg
    frame_cfg = dict(base_cfg)
    frame_cfg["door_line"] = transform_points(base_cfg["door_line"], matrix)
    frame_cfg["inside_point"] = transform_points([base_cfg["inside_point"]], matrix)[0]
    frame_cfg["outside_point"] = transform_points([base_cfg["outside_point"]], matrix)[0]
    if base_cfg.get("stabilization_points"):
        frame_cfg["stabilization_points"] = transform_points(base_cfg["stabilization_points"], matrix)
    return frame_cfg


class DoorStabilizer:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.enabled = bool(cfg["stabilization"]) and len(cfg["stabilization_points"]) >= 3
        self.base_points = np.array(cfg["stabilization_points"], dtype=np.float32)
        self.radius = cfg["stabilization_radius"]
        self.min_matches = cfg["stabilization_min_matches"]
        self.orb = cv2.ORB_create(nfeatures=cfg["stabilization_max_features"], fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reference_keypoints = None
        self.reference_descriptors = None
        self.reference_gray = None
        self.last_matrix = None

    def _make_mask(self, shape: tuple[int, int], points: np.ndarray) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        for x, y in points:
            cv2.circle(mask, (int(x), int(y)), self.radius, 255, -1)
        return mask

    def _initialize(self, gray: np.ndarray) -> np.ndarray:
        mask = self._make_mask(gray.shape, self.base_points)
        self.reference_keypoints, self.reference_descriptors = self.orb.detectAndCompute(gray, mask)
        self.reference_gray = gray
        self.last_matrix = np.eye(2, 3, dtype=np.float32)
        return self.last_matrix

    def _is_reasonable(self, matrix: np.ndarray) -> bool:
        a, _, tx = matrix[0]
        c, _, ty = matrix[1]
        scale = math.sqrt(a * a + c * c)
        rotation_deg = abs(math.degrees(math.atan2(c, a)))
        translation = math.sqrt(tx * tx + ty * ty)
        return 0.75 <= scale <= 1.30 and rotation_deg <= 20 and translation <= 420

    def update(self, frame) -> np.ndarray | None:
        if not self.enabled:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.reference_gray is None:
            return self._initialize(gray)

        expected_points = np.array(transform_points(self.base_points.tolist(), self.last_matrix), dtype=np.float32)
        current_mask = self._make_mask(gray.shape, expected_points)
        current_keypoints, current_descriptors = self.orb.detectAndCompute(gray, current_mask)
        if (
            self.reference_descriptors is None
            or current_descriptors is None
            or len(self.reference_descriptors) < 2
            or len(current_descriptors) < 2
        ):
            return self.last_matrix

        pairs = self.matcher.knnMatch(self.reference_descriptors, current_descriptors, k=2)
        good_matches = [a for a, b in pairs if a.distance < 0.72 * b.distance]
        if len(good_matches) < self.min_matches:
            return self.last_matrix

        reference_pts = np.float32([self.reference_keypoints[m.queryIdx].pt for m in good_matches])
        current_pts = np.float32([current_keypoints[m.trainIdx].pt for m in good_matches])
        matrix, inliers = cv2.estimateAffinePartial2D(
            reference_pts,
            current_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=4.0,
            maxIters=2500,
            confidence=0.995,
        )
        if matrix is not None and inliers is not None and int(inliers.sum()) >= self.min_matches:
            matrix = matrix.astype(np.float32)
            if self._is_reasonable(matrix):
                self.last_matrix = matrix
        return self.last_matrix


def foot_point(xyxy: list[float]) -> tuple[int, int]:
    x1, y1, x2, y2 = xyxy
    return (int((x1 + x2) / 2), int(y2))


def crossing_direction(prev_side: float, side: float, inside_sign: float, outside_sign: float) -> str | None:
    if prev_side == 0 or side == 0:
        return None
    crossed = math.copysign(1, prev_side) != math.copysign(1, side)
    if not crossed:
        return None

    side_sign = math.copysign(1, side)
    if side_sign == math.copysign(1, inside_sign):
        return "enter"
    if side_sign == math.copysign(1, outside_sign):
        return "exit"
    return None


def side_direction(side: float, inside_sign: float, outside_sign: float) -> str | None:
    if side == 0:
        return None
    side_sign = math.copysign(1, side)
    if side_sign == math.copysign(1, inside_sign):
        return "enter"
    if side_sign == math.copysign(1, outside_sign):
        return "exit"
    return None


def direction_zone(direction: str) -> str:
    return "inside" if direction == "enter" else "outside"


def side_zone(side: float, inside_sign: float, outside_sign: float) -> str | None:
    direction = side_direction(side, inside_sign, outside_sign)
    return direction_zone(direction) if direction else None


def draw_overlay(frame, cfg: dict[str, Any], entered: int, exited: int, states: dict[int, TrackState]) -> None:
    line = cfg["door_line"]
    p1, p2 = tuple(line[0]), tuple(line[1])
    inside = tuple(cfg["inside_point"])
    outside = tuple(cfg["outside_point"])
    total = entered + exited
    roi = corridor_polygon(line, cfg["door_roi_margin"], cfg["door_roi_endpoint_margin"])
    if roi:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [np.array(roi, dtype=np.int32)], (0, 180, 255))
        cv2.addWeighted(overlay, 0.10, frame, 0.90, 0, frame)
        cv2.polylines(frame, [np.array(roi, dtype=np.int32)], True, (0, 150, 220), 1)
    cv2.line(frame, p1, p2, (0, 220, 255), 3)
    cv2.circle(frame, inside, 7, (80, 255, 80), -1)
    cv2.circle(frame, outside, 7, (80, 140, 255), -1)
    cv2.putText(frame, "inside", (inside[0] + 10, inside[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 80), 2)
    cv2.putText(frame, "outside", (outside[0] + 10, outside[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 140, 255), 2)
    cv2.putText(frame, f"IN: {entered}  OUT: {exited}  TOTAL: {total}", (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 255, 255), 3)

    for point in cfg.get("stabilization_points", []):
        cv2.circle(frame, tuple(point), 4, (255, 80, 255), -1)

    for track_id, state in states.items():
        if not state.last_point:
            continue
        color = (60, 220, 60) if state.counted_events else (255, 160, 40)
        cv2.circle(frame, state.last_point, 4, color, -1)
        pending = f" {state.pending_direction}?" if state.pending_direction else ""
        cv2.putText(frame, f"ID {track_id}{pending}", (state.last_point[0] + 6, state.last_point[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
        for a, b in zip(state.history, state.history[1:]):
            cv2.line(frame, a, b, color, 2)


def run(args: argparse.Namespace) -> None:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: ultralytics. Install it with:\n"
            "    python -m pip install --user -r requirements.txt\n"
        ) from exc

    try:
        import lap  # noqa: F401 - required by Ultralytics ByteTrack/BOT-SORT internals.
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: lap. Ultralytics needs it for tracking people across frames.\n"
            "Install the project dependencies in your user site-packages with:\n"
            "    python -m pip install --user -r requirements.txt\n"
            "Then run this script again."
        ) from exc

    video_path = Path(args.video)
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(
            f"OpenCV could not open {video_path}. If this is a MOV codec issue, convert first:\n"
            "    ffmpeg -i entrance.mov -c:v libx264 -pix_fmt yuv420p entrance.mp4"
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    cfg = load_config(Path(args.config) if args.config else None, width, height)
    inside_sign = signed_side(tuple(cfg["inside_point"]), cfg["door_line"])
    outside_sign = signed_side(tuple(cfg["outside_point"]), cfg["door_line"])
    if math.copysign(1, inside_sign) == math.copysign(1, outside_sign):
        raise SystemExit("Config error: inside_point and outside_point must be on opposite sides of door_line.")

    model = YOLO(args.model)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    events_path = output_path.with_suffix(".events.csv")

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    states: dict[int, TrackState] = {}
    entered = 0
    exited = 0
    started_at = time.perf_counter()
    stabilizer = DoorStabilizer(cfg)

    with events_path.open("w", newline="", encoding="utf-8") as f:
        event_writer = csv.writer(f)
        event_writer.writerow(["frame", "time_sec", "track_id", "direction", "entered_total", "exited_total", "traffic_total", "net_inside"])

        results = model.track(
            source=str(video_path),
            stream=True,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS_ID],
            conf=cfg["confidence"],
            verbose=False,
        )

        for frame_index, result in enumerate(results):
            frame = result.orig_img.copy()
            matrix = stabilizer.update(frame)
            frame_cfg = transformed_config(cfg, matrix)
            frame_inside_sign = signed_side(tuple(frame_cfg["inside_point"]), frame_cfg["door_line"])
            frame_outside_sign = signed_side(tuple(frame_cfg["outside_point"]), frame_cfg["door_line"])
            seen_ids: set[int] = set()

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().tolist()
                ids = result.boxes.id.int().cpu().tolist()

                for xyxy, track_id in zip(boxes, ids):
                    x1, y1, x2, y2 = xyxy
                    if (x2 - x1) * (y2 - y1) < cfg["min_box_area"]:
                        continue

                    point = foot_point(xyxy)
                    side = signed_side(point, frame_cfg["door_line"])
                    state = states.setdefault(track_id, TrackState())
                    seen_ids.add(track_id)
                    current_zone = side_zone(side, frame_inside_sign, frame_outside_sign)

                    if state.confirmed_zone is None and abs(signed_distance(point, frame_cfg["door_line"])) >= cfg["confirmation_distance"]:
                        state.confirmed_zone = current_zone

                    if state.last_side is not None and frame_index - state.last_event_frame >= cfg["event_cooldown_frames"]:
                        direction = crossing_direction(state.last_side, side, frame_inside_sign, frame_outside_sign)
                        if direction and is_in_door_corridor(
                            point,
                            frame_cfg["door_line"],
                            cfg["door_roi_margin"],
                            cfg["door_roi_endpoint_margin"],
                        ) and state.confirmed_zone != direction_zone(direction):
                            state.pending_direction = direction
                            state.pending_since_frame = frame_index
                            state.pending_stable_frames = 0

                    if state.pending_direction:
                        current_direction = side_direction(side, frame_inside_sign, frame_outside_sign)
                        if frame_index - state.pending_since_frame > cfg["confirmation_timeout_frames"]:
                            state.pending_direction = None
                            state.pending_stable_frames = 0
                        elif current_direction != state.pending_direction:
                            state.pending_direction = None
                            state.pending_stable_frames = 0
                        else:
                            state.pending_stable_frames += 1

                    stable_enough = state.pending_stable_frames >= cfg["confirmation_frames"]
                    deep_enough = abs(signed_distance(point, frame_cfg["door_line"])) >= cfg["confirmation_distance"]
                    if state.pending_direction and (stable_enough or deep_enough):
                        if state.pending_direction == "enter":
                            entered += 1
                            state.counted_events += 1
                            state.last_event_frame = frame_index
                            event_writer.writerow([frame_index, round(frame_index / fps, 2), track_id, "enter", entered, exited, entered + exited, entered - exited])
                        elif state.pending_direction == "exit":
                            exited += 1
                            state.counted_events += 1
                            state.last_event_frame = frame_index
                            event_writer.writerow([frame_index, round(frame_index / fps, 2), track_id, "exit", entered, exited, entered + exited, entered - exited])
                        state.confirmed_zone = direction_zone(state.pending_direction)
                        state.pending_direction = None
                        state.pending_stable_frames = 0

                    state.previous_side = state.last_side
                    state.last_side = side
                    state.last_point = point
                    state.last_seen_frame = frame_index
                    state.history.append(point)
                    state.history = state.history[-cfg["trail_length"] :]

                    color = (60, 220, 60) if state.counted_events else (255, 160, 40)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

            stale = [tid for tid, state in states.items() if frame_index - state.last_seen_frame > cfg["max_lost_age"]]
            for tid in stale:
                del states[tid]

            draw_overlay(frame, frame_cfg, entered, exited, states)
            writer.write(frame)

            if args.progress_interval > 0 and (
                frame_index == 0 or (frame_index + 1) % args.progress_interval == 0
            ):
                processed = frame_index + 1
                elapsed = time.perf_counter() - started_at
                processing_fps = processed / elapsed if elapsed > 0 else 0
                if total_frames > 0 and processing_fps > 0:
                    pct = processed / total_frames * 100
                    remaining = max(total_frames - processed, 0) / processing_fps
                    print(
                        f"\rProgress: {processed}/{total_frames} frames "
                        f"({pct:5.1f}%) | elapsed {format_seconds(elapsed)} "
                        f"| ETA {format_seconds(remaining)} | speed {processing_fps:.2f} fps "
                        f"| in {entered} out {exited} total {entered + exited}",
                        end="",
                        flush=True,
                    )
                else:
                    print(
                        f"\rProgress: {processed} frames | elapsed {format_seconds(elapsed)} "
                        f"| speed {processing_fps:.2f} fps | in {entered} out {exited} total {entered + exited}",
                        end="",
                        flush=True,
                    )

    writer.release()
    print()
    print(f"Number of people entering: {entered}")
    print(f"Number of people exiting: {exited}")
    print(f"Total door traffic: {entered + exited}")
    print(f"Net people inside: {entered - exited}")
    print(f"Annotated video: {output_path}")
    print(f"Events CSV: {events_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count people entering through a doorway.")
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--config", default="config.example.json", help="JSON config with door_line and inside_point.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path/name. yolov8n.pt is small and CPU-friendly.")
    parser.add_argument("--output", default="outputs/annotated_entry_count.mp4", help="Annotated output video.")
    parser.add_argument("--progress-interval", type=int, default=30, help="Print progress every N frames. Use 0 to disable.")
    return parser.parse_args()


def format_seconds(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    return f"{minutes:02d}m{secs:02d}s"


if __name__ == "__main__":
    run(parse_args())
