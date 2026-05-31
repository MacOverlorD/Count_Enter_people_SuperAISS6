r"""
Interactive helper for creating config.json from a video frame.

Usage:
    python calibrate_config.py --video C:\path\to\entrance.mov --frame 300 --output config.json

Click at least four points:
1. left/start point of the doorway counting line
2. right/end point of the doorway counting line
3. any point on the inside/entry side
4. any point on the outside/exit side
5+. stable reference points on the door/wall for handheld-camera stabilization

Keys:
    r / Backspace / Delete = reset clicks
    s / Enter / Space = save after at least 4 clicks
    h = hide/show suggested reference points
    q or Esc = quit without saving
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def suggest_reference_points(frame, max_points: int) -> list[tuple[int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    # Avoid the bottom media-control area if the user calibrates from a screen recording.
    mask = np.ones(gray.shape, dtype=np.uint8) * 255
    h, w = gray.shape
    mask[:80, :] = 0
    mask[int(h * 0.88) :, :] = 0

    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_points,
        qualityLevel=0.01,
        minDistance=28,
        mask=mask,
        blockSize=7,
        useHarrisDetector=False,
    )
    if corners is None:
        return []
    return [(int(x), int(y)) for [[x, y]] in corners]


def draw(frame, points: list[tuple[int, int]], suggestions: list[tuple[int, int]], show_suggestions: bool) -> None:
    labels = ["door line p1", "door line p2", "inside point", "outside point"]
    colors = [(0, 220, 255), (0, 220, 255), (80, 255, 80), (80, 140, 255)]

    for idx, point in enumerate(points):
        color = colors[idx] if idx < len(colors) else (255, 80, 255)
        label = labels[idx] if idx < len(labels) else f"stabilize {idx - 3}"
        cv2.circle(frame, point, 7, color, -1)
        cv2.putText(
            frame,
            label,
            (point[0] + 10, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    if len(points) >= 2:
        cv2.line(frame, points[0], points[1], (0, 220, 255), 3)

    if show_suggestions:
        used = set(points)
        for point in suggestions:
            if point in used:
                continue
            cv2.drawMarker(frame, point, (255, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=11, thickness=1)

    instructions = [
        "Click: 1) line start  2) line end  3) inside  4) outside  5+) stable door/wall points",
        "Cyan crosses = suggested refs | Keys: s/Enter/Space save | r/Backspace reset | h hide/show | q/Esc quit",
    ]
    y = 30
    for text in instructions:
        cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 3)
        cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 30), 1)
        y += 32


def main() -> None:
    parser = argparse.ArgumentParser(description="Click doorway line and inside point to create config JSON.")
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--frame", type=int, default=0, help="Frame number to use for calibration.")
    parser.add_argument("--output", default="config.json", help="Output config JSON path.")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--min-box-area", type=int, default=900)
    parser.add_argument("--max-lost-age", type=int, default=30)
    parser.add_argument("--trail-length", type=int, default=18)
    parser.add_argument("--suggestions", type=int, default=90, help="Number of suggested reference corners to draw. Use 0 to disable.")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, base_frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read frame {args.frame} from {args.video}")

    points: list[tuple[int, int]] = []
    suggestions = suggest_reference_points(base_frame, args.suggestions) if args.suggestions > 0 else []
    show_suggestions = True
    window = "Door counter calibration"

    def on_mouse(event, x, y, flags, param) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            print(f"Point {len(points)}: [{x}, {y}]")

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        frame = base_frame.copy()
        draw(frame, points, suggestions, show_suggestions)
        cv2.imshow(window, frame)
        key = cv2.waitKey(30) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            print("Quit without saving.")
            break
        if key in (ord("r"), ord("R"), 8, 127):
            points.clear()
            print("Reset points.")
        if key in (ord("h"), ord("H")):
            show_suggestions = not show_suggestions
            print(f"Suggestions: {'show' if show_suggestions else 'hide'}")
        if key in (ord("s"), ord("S"), 13, 10, 32):
            if len(points) < 4:
                print("Need at least 4 points before saving.")
                continue

            config = {
                "door_line": [list(points[0]), list(points[1])],
                "inside_point": list(points[2]),
                "outside_point": list(points[3]),
                "stabilization": True,
                "stabilization_mode": "orb",
                "stabilization_points": [list(point) for point in points[4:]],
                "stabilization_radius": 110,
                "stabilization_max_features": 1200,
                "stabilization_min_matches": 10,
                "confidence": args.confidence,
                "min_box_area": args.min_box_area,
                "max_lost_age": args.max_lost_age,
                "event_cooldown_frames": 20,
                "door_roi_margin": 70,
                "door_roi_endpoint_margin": 35,
                "confirmation_frames": 3,
                "confirmation_distance": 25,
                "confirmation_timeout_frames": 45,
                "trail_length": args.trail_length,
            }
            output = Path(args.output)
            output.write_text(json.dumps(config, indent=2), encoding="utf-8")
            print(f"Saved: {output}")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
