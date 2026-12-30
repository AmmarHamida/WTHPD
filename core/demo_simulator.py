"""
Interactive Room Demo — a realistic 60-second desk scenario.

Generates ground-truth multi-object trajectories, renders a stylised room for every
frame, and emits *noisy simulated tracker detections* (bbox jitter, confidence noise,
dropouts and a one-frame ghost detection). Those detections are fed through the real
`TrackStateManager` (EMA smoothing, velocity, zones) and then through the real
Stage 3–6 engines. YOLO is intentionally NOT run on the synthetic drawings — synthetic
shapes are not COCO objects — exactly as the spec requires.

Storyline (timestamps in seconds):
    00–04  empty room: desk, laptop, phone, book, bottle, backpack on the floor
    04–09  person enters from the left door and sits at the desk
    09–22  person works on the laptop                         (INTERACTION)
    22–26  phone is slid from the right of the desk to the left  (MOVED)
    26–34  person works on the laptop again
    36–45  laptop is carried across the desk toward the backpack (MOVED, ZONE_CHANGED)
    44–47  laptop is lowered into the backpack and vanishes     (CONTAINED ⭐)
    48–52  person walks back, picks up the phone and pockets it (TAKEN_BY_PERSON)
    52–57  person exits through the left door                  (PERSON_EXITED)
    57–60  laptop no longer on the desk; scene is quiet
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.settings import hex_to_bgr

Box = Tuple[float, float, float, float]


def _interp(t: float, keys: List[Tuple[float, ...]]) -> Tuple[float, ...]:
    ts = [k[0] for k in keys]
    dims = len(keys[0]) - 1
    return tuple(float(np.interp(t, ts, [k[d + 1] for k in keys])) for d in range(dims))


def _smoothstep_keys(keys: List[Tuple[float, ...]], t: float) -> Tuple[float, ...]:
    """Ease-in/out between keyframes so motion looks natural (not robotic)."""
    if t <= keys[0][0]:
        return tuple(keys[0][1:])
    if t >= keys[-1][0]:
        return tuple(keys[-1][1:])
    for a, b in zip(keys, keys[1:]):
        if a[0] <= t <= b[0]:
            u = (t - a[0]) / max(1e-6, b[0] - a[0])
            u = u * u * (3 - 2 * u)
            return tuple(av + (bv - av) * u for av, bv in zip(a[1:], b[1:]))
    return tuple(keys[-1][1:])


class RoomDemoSimulator:
    """Deterministic 60 s room scenario generator (renders frames + noisy detections)."""

    TRACK_IDS = {"person": 1, "laptop": 2, "backpack": 3, "phone": 4, "book": 5, "bottle": 6, "desk": 7}
    BASE_CONF = {"person": 0.89, "laptop": 0.84, "backpack": 0.78, "phone": 0.63, "book": 0.70,
                 "bottle": 0.67, "desk": 0.74, "cup": 0.36}

    DESK: Box = (0.15, 0.52, 0.75, 0.80)
    BOOK: Box = (0.19, 0.485, 0.27, 0.535)
    BOTTLE: Box = (0.685, 0.40, 0.715, 0.535)
    BACKPACK: Box = (0.82, 0.56, 0.95, 0.88)

    PERSON_X = [(4.0, -0.07), (9.0, 0.46), (22.0, 0.47), (23.5, 0.57), (26.0, 0.42), (36.0, 0.45),
                (40.0, 0.62), (43.0, 0.72), (46.0, 0.74), (47.5, 0.74), (50.5, 0.40), (52.0, 0.40),
                (57.2, -0.12)]
    LAPTOP_C = [(0.0, 0.455, 0.48), (36.0, 0.455, 0.48), (40.0, 0.66, 0.49), (43.0, 0.85, 0.60),
                (45.0, 0.885, 0.66), (46.8, 0.885, 0.70)]
    PHONE_C = [(0.0, 0.61, 0.53), (23.0, 0.61, 0.53), (26.0, 0.34, 0.53), (50.5, 0.34, 0.53),
               (52.0, 0.385, 0.43)]

    def __init__(self, duration: float = 60.0, fps: float = 5.0, width: int = 960, height: int = 540,
                 seed: int = 7):
        self.duration = float(duration)
        self.fps = float(fps)
        self.width, self.height = int(width), int(height)
        self.seed = int(seed)
        self.frame_count = int(round(self.duration * self.fps))
        self._plate = self._render_plate()
        rng = np.random.default_rng(self.seed)
        self._noise = rng.normal(0, 3.0, (self.height, self.width, 1)).astype(np.float32)

    # ------------------------------------------------------------------ ground truth
    def ts(self, frame_idx: int) -> float:
        return frame_idx / self.fps

    def ground_truth(self, t: float) -> Dict[str, Tuple[str, Box]]:
        gt: Dict[str, Tuple[str, Box]] = {
            "desk#7": ("desk", self.DESK),
            "book#5": ("book", self.BOOK),
            "bottle#6": ("bottle", self.BOTTLE),
            "backpack#3": ("backpack", self.BACKPACK),
        }
        # Laptop: carried toward the bag, shrinks (top hidden by the bag) and vanishes at 46.8 s.
        if t < 46.8:
            cx, cy = _interp(t, self.LAPTOP_C)
            w, h = 0.15, 0.16
            if t > 43.6:
                k = min(1.0, (t - 43.6) / 3.2)
                w, h = 0.15 - 0.05 * k, 0.16 - 0.10 * k
            gt["laptop#2"] = ("laptop", (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        # Phone: slid left at 23–26 s, picked up 50.5–52 s and pocketed.
        if t < 52.0:
            cx, cy = _interp(t, self.PHONE_C)
            gt["phone#4"] = ("phone", (cx - 0.02, cy - 0.024, cx + 0.02, cy + 0.024))
        # Person
        if 4.0 <= t <= 57.2:
            cx = _smoothstep_keys(self.PERSON_X, t)[0]
            if 9.0 <= t <= 22 or 26 <= t <= 34:
                cx += 0.006 * math.sin(t * 1.3)
            walking = not (9.0 <= t <= 22 or 26 <= t <= 34)
            bob = 0.006 * math.sin(t * 9.0) if walking else 0.0
            box = (cx - 0.08, 0.15 + bob, cx + 0.08, 0.81 + bob)
            if box[2] > 0.03 and box[0] < 0.97:
                gt["person#1"] = ("person", box)
        return gt

    # ------------------------------------------------------------------ detections
    def detections(self, frame_idx: int) -> List[Dict]:
        """Noisy tracker output for one frame (pixels, ByteTrack-like ids)."""
        t = self.ts(frame_idx)
        rng = np.random.default_rng(self.seed * 100_003 + frame_idx)
        out: List[Dict] = []
        for label, (cls, box) in self.ground_truth(t).items():
            if cls != "person" and cls != "desk" and rng.random() < 0.025:
                continue  # detector dropout
            jitter = rng.normal(0, 0.0022, 4)
            x1, y1, x2, y2 = (np.array(box) + jitter).tolist()
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(1.0, x2), min(1.0, y2)
            if x2 - x1 < 0.012 or y2 - y1 < 0.012:
                continue
            conf = float(np.clip(self.BASE_CONF[cls] + rng.normal(0, 0.045), 0.31, 0.98))
            out.append({
                "track_id": int(label.split("#")[1]), "class_name": cls, "confidence": conf,
                "x1": x1 * self.width, "y1": y1 * self.height, "x2": x2 * self.width, "y2": y2 * self.height,
            })
        # One-frame ghost detection (must be filtered out by the stability rule).
        if abs(t - 15.0) < 1e-6:
            out.append({"track_id": 99, "class_name": "cup", "confidence": 0.34,
                        "x1": 0.30 * self.width, "y1": 0.47 * self.height,
                        "x2": 0.33 * self.width, "y2": 0.52 * self.height})
        return out

    # ------------------------------------------------------------------ rendering
    def _px(self, box: Box) -> Tuple[int, int, int, int]:
        return (int(box[0] * self.width), int(box[1] * self.height), int(box[2] * self.width), int(box[3] * self.height))

    def _render_plate(self) -> np.ndarray:
        W, H = self.width, self.height
        img = np.zeros((H, W, 3), np.uint8)
        horizon = int(0.62 * H)
        top, bottom = np.array([42, 34, 27], np.float32), np.array([71, 58, 48], np.float32)
        for y in range(horizon):
            img[y, :] = (top + (bottom - top) * (y / horizon)).astype(np.uint8)
        f0, f1 = np.array([38, 48, 58], np.float32), np.array([22, 28, 34], np.float32)
        for y in range(horizon, H):
            img[y, :] = (f0 + (f1 - f0) * ((y - horizon) / max(1, H - horizon))).astype(np.uint8)
        cv2.line(img, (0, horizon), (W, horizon), (90, 80, 70), 2, cv2.LINE_AA)
        for k in range(-6, 14):  # floor perspective lines
            x_far = int(W / 2 + k * W * 0.08)
            x_near = int(W / 2 + k * W * 0.22)
            cv2.line(img, (x_far, horizon), (x_near, H), (46, 56, 66), 1, cv2.LINE_AA)
        # Door (left) — the entrance/exit.
        cv2.rectangle(img, (0, int(0.14 * H)), (int(0.075 * W), int(0.70 * H)), (52, 72, 92), -1)
        cv2.rectangle(img, (0, int(0.14 * H)), (int(0.075 * W), int(0.70 * H)), (90, 110, 130), 2)
        cv2.circle(img, (int(0.062 * W), int(0.44 * H)), 4, (150, 190, 210), -1, cv2.LINE_AA)
        # Window
        wx1, wy1, wx2, wy2 = int(0.36 * W), int(0.08 * H), int(0.62 * W), int(0.32 * H)
        for y in range(wy1, wy2):
            u = (y - wy1) / max(1, wy2 - wy1)
            img[y, wx1:wx2] = (int(170 - 60 * u), int(130 - 40 * u), int(70 - 20 * u))
        cv2.rectangle(img, (wx1, wy1), (wx2, wy2), (120, 120, 120), 3)
        cv2.line(img, ((wx1 + wx2) // 2, wy1), ((wx1 + wx2) // 2, wy2), (120, 120, 120), 2)
        # Wall poster + shelf
        cv2.rectangle(img, (int(0.79 * W), int(0.12 * H)), (int(0.90 * W), int(0.30 * H)), (95, 60, 120), -1)
        cv2.rectangle(img, (int(0.79 * W), int(0.12 * H)), (int(0.90 * W), int(0.30 * H)), (180, 170, 200), 2)
        cv2.line(img, (int(0.12 * W), int(0.38 * H)), (int(0.30 * W), int(0.38 * H)), (60, 90, 120), 4)
        return img

    def _draw_desk(self, img: np.ndarray) -> None:
        x1, y1, x2, y2 = self._px(self.DESK)
        top_h = int(0.05 * self.height)
        cv2.rectangle(img, (x1, y1), (x2, y1 + top_h), (45, 85, 125), -1)
        cv2.rectangle(img, (x1, y1), (x2, y1 + top_h), (70, 120, 165), 2)
        cv2.rectangle(img, (x1 + 10, y1 + top_h), (x1 + 26, y2), (35, 60, 90), -1)
        cv2.rectangle(img, (x2 - 26, y1 + top_h), (x2 - 10, y2), (35, 60, 90), -1)
        cv2.rectangle(img, (x1 + 40, y1 + top_h), (x2 - 40, y1 + top_h + int(0.07 * self.height)), (40, 70, 105), -1)

    def _draw_object(self, img: np.ndarray, cls: str, box: Box) -> None:
        x1, y1, x2, y2 = self._px(box)
        w, h = x2 - x1, y2 - y1
        if cls == "laptop":
            base_h = max(3, int(h * 0.18))
            cv2.rectangle(img, (x1 + int(w * 0.06), y1), (x2 - int(w * 0.06), y2 - base_h), (60, 60, 64), -1)
            cv2.rectangle(img, (x1 + int(w * 0.11), y1 + 4), (x2 - int(w * 0.11), y2 - base_h - 4), (210, 150, 70), -1)
            cv2.line(img, (x1 + int(w * 0.2), y1 + int(h * 0.3)), (x2 - int(w * 0.3), y1 + int(h * 0.3)), (250, 220, 180), 1)
            cv2.rectangle(img, (x1, y2 - base_h), (x2, y2), (120, 120, 126), -1)
        elif cls == "phone":
            cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 24), -1)
            cv2.rectangle(img, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (140, 90, 40), -1)
        elif cls == "book":
            cv2.rectangle(img, (x1, y1), (x2, y2), (60, 60, 170), -1)
            cv2.rectangle(img, (x1, y1), (x1 + max(3, w // 8), y2), (40, 40, 120), -1)
            cv2.line(img, (x1 + w // 4, y1 + h // 3), (x2 - 4, y1 + h // 3), (200, 200, 230), 1)
        elif cls == "bottle":
            cv2.rectangle(img, (x1, y1 + h // 5), (x2, y2), (200, 170, 90), -1)
            cv2.rectangle(img, (x1 + w // 4, y1), (x2 - w // 4, y1 + h // 5), (230, 230, 230), -1)
        elif cls == "backpack":
            cv2.rectangle(img, (x1 + 6, y1), (x2 - 6, y1 + h // 3), (40, 90, 110), 6, cv2.LINE_AA)
            cv2.rectangle(img, (x1, y1 + h // 6), (x2, y2), (40, 105, 140), -1)
            cv2.rectangle(img, (x1 + w // 6, y1 + h // 2), (x2 - w // 6, y2 - h // 10), (32, 85, 115), -1)
            cv2.line(img, (x1 + 4, y1 + h // 6 + 6), (x2 - 4, y1 + h // 6 + 6), (25, 60, 80), 3)

    def _draw_person(self, img: np.ndarray, box: Box, t: float) -> None:
        x1, y1, x2, y2 = self._px(box)
        w, h = x2 - x1, y2 - y1
        cx = (x1 + x2) // 2
        skin, shirt, pants = (120, 160, 205), (150, 120, 40), (70, 50, 40)
        cv2.circle(img, (cx, y1 + int(h * 0.09)), int(h * 0.085), skin, -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, y1 + int(h * 0.06)), (int(h * 0.088), int(h * 0.06)), 0, 180, 360, (40, 40, 50), -1)
        cv2.rectangle(img, (x1 + int(w * 0.16), y1 + int(h * 0.19)), (x2 - int(w * 0.16), y1 + int(h * 0.58)), shirt, -1)
        swing = int(w * 0.10 * math.sin(t * 6))
        cv2.line(img, (x1 + int(w * 0.18), y1 + int(h * 0.22)), (x1 + int(w * 0.05) + swing, y1 + int(h * 0.52)), shirt, max(4, w // 9), cv2.LINE_AA)
        cv2.line(img, (x2 - int(w * 0.18), y1 + int(h * 0.22)), (x2 - int(w * 0.05) - swing, y1 + int(h * 0.52)), shirt, max(4, w // 9), cv2.LINE_AA)
        cv2.line(img, (cx - w // 7, y1 + int(h * 0.58)), (cx - w // 7 - swing // 2, y2), pants, max(5, w // 7), cv2.LINE_AA)
        cv2.line(img, (cx + w // 7, y1 + int(h * 0.58)), (cx + w // 7 + swing // 2, y2), pants, max(5, w // 7), cv2.LINE_AA)

    def render(self, frame_idx: int) -> np.ndarray:
        """Render the raw (un-annotated) camera frame at `frame_idx`."""
        t = self.ts(frame_idx)
        img = self._plate.copy()
        gt = self.ground_truth(t)
        if "person#1" in gt:  # the person is behind the desk plane
            self._draw_person(img, gt["person#1"][1], t)
        self._draw_desk(img)
        for label in ("book#5", "bottle#6", "phone#4", "laptop#2"):
            if label in gt:
                self._draw_object(img, gt[label][0], gt[label][1])
        self._draw_object(img, "backpack", self.BACKPACK)  # drawn last → occludes the laptop going in
        noisy = img.astype(np.float32) + self._noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def background(self) -> np.ndarray:
        """Clean room plate (desk + static objects, no person) for heatmaps."""
        return self.render(0)

    def meta_dict(self) -> Dict:
        return {
            "path": "demo://interactive-room", "fps": self.fps, "frame_count": self.frame_count,
            "width": self.width, "height": self.height, "duration_sec": self.duration,
            "stride": 1, "target_fps": self.fps, "effective_fps": self.fps,
            "duration_str": f"{int(self.duration) // 60:02d}:{int(self.duration) % 60:02d}",
        }

    def accent(self) -> Tuple[int, int, int]:
        return hex_to_bgr("#38BDF8")
