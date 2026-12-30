"""
Stage 2 — CPU multi-object tracking.

* `YoloByteTracker` wraps Ultralytics YOLO (yolo11n → yolov8n fallback) + ByteTrack,
  forcing CPU unless CUDA is genuinely available.
* `TrackStateManager` is detector-agnostic: it applies EMA centroid smoothing
  (anti-jitter), velocity estimation, zone assignment and builds the per-frame
  `tracks_df` records. The synthetic demo feeds its simulated detections through the
  very same manager so both paths produce identical schemas.
* `draw_annotations` renders the futuristic CV overlay (corner-accented boxes, ID
  pills, trajectory trails, zones, HUD) used for the annotated video and keyframes.
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config.settings import (
    DEFAULT_MODEL,
    EMA_ALPHA,
    FALLBACK_MODEL,
    INDOOR_CLASS_IDS,
    PALETTE,
    TRACKER_CFG,
    TRAIL_LENGTH,
    class_color_bgr,
    hex_to_bgr,
    normalize_class,
)
from core.video_processor import fmt_ts

log = logging.getLogger("wthpd.tracker")

TRACK_COLUMNS = [
    "frame_idx", "timestamp_sec", "timestamp_str", "track_id", "object_label", "class_name",
    "x1", "y1", "x2", "y2", "cx_norm", "cy_norm", "velocity_norm", "zone", "confidence",
]


# --------------------------------------------------------------------------------------
# Device / model helpers
# --------------------------------------------------------------------------------------
def select_device() -> str:
    """CUDA only when it is really usable, CPU otherwise — never crash without a GPU."""
    try:
        import torch  # noqa: WPS433

        if torch.cuda.is_available():
            torch.zeros(1).cuda()
            return "cuda:0"
    except Exception:  # pragma: no cover - environment specific
        pass
    return "cpu"


def ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401, WPS433

        return True
    except Exception:
        return False


def load_yolo(model_name: str = DEFAULT_MODEL):
    """Load YOLO weights with automatic yolo11n → yolov8n fallback."""
    from ultralytics import YOLO  # noqa: WPS433

    tried: List[str] = []
    for name in dict.fromkeys([model_name, DEFAULT_MODEL, FALLBACK_MODEL]):
        try:
            model = YOLO(name)
            log.info("Loaded detector %s", name)
            return model, name
        except Exception as exc:  # pragma: no cover - network / weights specific
            tried.append(f"{name}: {exc}")
            log.warning("Could not load %s (%s)", name, exc)
    raise RuntimeError("Unable to load any YOLO model → " + " | ".join(tried))


# --------------------------------------------------------------------------------------
# Detector-agnostic track state (EMA smoothing, velocity, zones, records)
# --------------------------------------------------------------------------------------
class TrackStateManager:
    """Turns raw per-frame tracked boxes into smoothed `tracks_df` records."""

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        zone_manager=None,
        ema_alpha: float = EMA_ALPHA,
        trail_len: int = TRAIL_LENGTH,
        reset_gap_sec: float = 2.0,
    ):
        self.w = float(frame_w)
        self.h = float(frame_h)
        self.zones = zone_manager
        self.alpha = float(ema_alpha)
        self.reset_gap = reset_gap_sec
        self._ema: Dict[str, Tuple[float, float, float]] = {}  # label -> (cx, cy, ts)
        self.trails: Dict[str, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=trail_len))
        self.records: List[Dict] = []

    def update(self, frame_idx: int, ts: float, raw_dets: Sequence[Dict]) -> List[Dict]:
        """`raw_dets`: dicts with track_id, class_name, confidence, x1, y1, x2, y2 (pixels)."""
        # Desk observations first so zone membership uses the freshest desk estimate.
        if self.zones is not None:
            for d in raw_dets:
                if normalize_class(d["class_name"]) == "desk":
                    self.zones.observe_desk(
                        d["x1"] / self.w, d["y1"] / self.h, d["x2"] / self.w, d["y2"] / self.h
                    )
        out: List[Dict] = []
        ts_str = fmt_ts(ts)
        for d in raw_dets:
            cls = normalize_class(d["class_name"])
            tid = int(d["track_id"])
            label = f"{cls}#{tid}"
            x1, y1, x2, y2 = (float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]))
            x1, x2 = max(0.0, min(x1, x2)), min(self.w, max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(self.h, max(y1, y2))
            cx, cy = (x1 + x2) / 2.0 / self.w, (y1 + y2) / 2.0 / self.h
            prev = self._ema.get(label)
            if prev is None or ts - prev[2] > self.reset_gap:
                sx, sy, vel = cx, cy, 0.0
            else:
                sx = self.alpha * cx + (1 - self.alpha) * prev[0]
                sy = self.alpha * cy + (1 - self.alpha) * prev[1]
                dt = max(1e-3, ts - prev[2])
                vel = math.hypot(sx - prev[0], sy - prev[1]) / dt
            self._ema[label] = (sx, sy, ts)
            self.trails[label].append((int(sx * self.w), int(sy * self.h)))
            zone = self.zones.assign(sx, sy) if self.zones is not None else "Unknown"
            rec = {
                "frame_idx": int(frame_idx),
                "timestamp_sec": round(float(ts), 3),
                "timestamp_str": ts_str,
                "track_id": tid,
                "object_label": label,
                "class_name": cls,
                "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                "cx_norm": round(sx, 5),
                "cy_norm": round(sy, 5),
                "velocity_norm": round(vel, 5),
                "zone": zone,
                "confidence": round(float(d.get("confidence", 0.0)), 4),
            }
            out.append(rec)
        self.records.extend(out)
        return out

    def trails_for(self, labels: Iterable[str]) -> Dict[str, List[Tuple[int, int]]]:
        return {lb: list(self.trails.get(lb, [])) for lb in labels}


# --------------------------------------------------------------------------------------
# YOLO + ByteTrack wrapper
# --------------------------------------------------------------------------------------
class YoloByteTracker:
    """Thin, CPU-safe wrapper around `model.track(..., tracker='bytetrack.yaml')`."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        imgsz: int = 480,
        conf: float = 0.3,
        all_classes: bool = False,
        device: Optional[str] = None,
    ):
        self.model, self.model_name = load_yolo(model_name)
        self.device = device or select_device()
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.classes = None if all_classes else list(INDOOR_CLASS_IDS)
        self.names = getattr(self.model, "names", {}) or {}
        try:
            import torch  # noqa: WPS433

            if self.device == "cpu":
                torch.set_num_threads(max(1, torch.get_num_threads()))
        except Exception:  # pragma: no cover
            pass

    def track(self, frame: np.ndarray) -> List[Dict]:
        results = self.model.track(
            frame, persist=True, tracker=TRACKER_CFG, device=self.device, imgsz=self.imgsz,
            conf=self.conf, classes=self.classes, verbose=False,
        )
        dets: List[Dict] = []
        if not results:
            return dets
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), tid, cid, cf in zip(xyxy, ids, cls_ids, confs):
            dets.append({
                "track_id": int(tid),
                "class_name": normalize_class(str(self.names.get(int(cid), cid))),
                "confidence": float(cf),
                "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
            })
        return dets

    def reset(self) -> None:
        """Reset ByteTrack state between videos."""
        try:
            predictor = getattr(self.model, "predictor", None)
            if predictor is not None and getattr(predictor, "trackers", None):
                for t in predictor.trackers:
                    t.reset()
        except Exception:  # pragma: no cover
            pass


# --------------------------------------------------------------------------------------
# Futuristic overlay renderer
# --------------------------------------------------------------------------------------
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _blend_rect(img: np.ndarray, p1, p2, color, alpha: float) -> None:
    x1, y1 = max(0, int(p1[0])), max(0, int(p1[1]))
    x2, y2 = min(img.shape[1], int(p2[0])), min(img.shape[0], int(p2[1]))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)


def _corner_box(img, x1, y1, x2, y2, color, thickness=2, frac=0.22) -> None:
    w, h = x2 - x1, y2 - y1
    lx, ly = max(6, int(w * frac)), max(6, int(h * frac))
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * lx, py), color, thickness, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * ly), color, thickness, cv2.LINE_AA)


def _dashed_rect(img, x1, y1, x2, y2, color, dash=12, thickness=1) -> None:
    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        length = int(math.hypot(bx - ax, by - ay))
        for s in range(0, length, dash * 2):
            e = min(s + dash, length)
            p = (int(ax + (bx - ax) * s / max(1, length)), int(ay + (by - ay) * s / max(1, length)))
            q = (int(ax + (bx - ax) * e / max(1, length)), int(ay + (by - ay) * e / max(1, length)))
            cv2.line(img, p, q, color, thickness, cv2.LINE_AA)


def _pill(img, text, x, y, color, scale=0.45, text_color=(255, 255, 255)) -> None:
    (tw, th), base = cv2.getTextSize(text, _FONT, scale, 1)
    pad = 4
    y = max(th + 2 * pad, y)
    x = max(0, min(x, img.shape[1] - tw - 2 * pad))
    _blend_rect(img, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), color, 0.85)
    cv2.putText(img, text, (x + pad, y - pad), _FONT, scale, text_color, 1, cv2.LINE_AA)


def draw_annotations(
    frame: np.ndarray,
    detections: Sequence[Dict],
    zones: Sequence = (),
    trails: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    hud: Optional[Dict[str, str]] = None,
    highlight: Optional[Dict[str, str]] = None,
    caption: Optional[str] = None,
    dim_others: bool = False,
) -> np.ndarray:
    """Draw the WTHPD? overlay on a copy of `frame`.

    `detections` rows need: object_label, class_name, x1..y2 (pixels), confidence.
    `highlight` maps object_label → role text (e.g. {"laptop#2": "OBJECT", "backpack#3": "CONTAINER"}).
    """
    img = frame.copy()
    H, W = img.shape[:2]
    scale = max(0.4, min(1.2, W / 1280.0 * 1.1))
    highlight = highlight or {}

    if dim_others and highlight:
        _blend_rect(img, (0, 0), (W, H), (11, 15, 25), 0.35)

    # Zones
    for z in zones or []:
        try:
            zx1, zy1, zx2, zy2 = int(z.x1 * W), int(z.y1 * H), int(z.x2 * W), int(z.y2 * H)
            zc = hex_to_bgr(PALETTE["violet"] if z.kind == "desk" else PALETTE["cyan"])
            _blend_rect(img, (zx1, zy1), (zx2, zy2), zc, 0.06)
            _dashed_rect(img, zx1, zy1, zx2, zy2, zc, dash=max(6, int(10 * scale)), thickness=1)
            cv2.putText(img, z.name.upper(), (zx1 + 6, max(14, zy1 + int(16 * scale))), _FONT,
                        0.42 * scale, zc, 1, cv2.LINE_AA)
        except Exception:
            continue

    # Trails
    if trails:
        for label, pts in trails.items():
            if len(pts) < 2:
                continue
            color = class_color_bgr(label.split("#")[0])
            for i in range(1, len(pts)):
                a = i / len(pts)
                c = tuple(int(v * (0.35 + 0.65 * a)) for v in color)
                cv2.line(img, pts[i - 1], pts[i], c, max(1, int(2 * a * scale + 1)), cv2.LINE_AA)
            cv2.circle(img, pts[-1], max(2, int(3 * scale)), color, -1, cv2.LINE_AA)

    # Boxes
    ordered = sorted(detections, key=lambda d: d.get("object_label") in highlight)
    for d in ordered:
        label = str(d.get("object_label", "?"))
        cls = str(d.get("class_name", label.split("#")[0]))
        x1, y1, x2, y2 = (int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"]))
        color = class_color_bgr(cls)
        is_hl = label in highlight
        if dim_others and highlight and not is_hl:
            color = tuple(int(c * 0.55) for c in color)
        thick = max(1, int((3 if is_hl else 2) * scale))
        if is_hl:
            glow = hex_to_bgr(PALETTE["rose"] if highlight[label] in ("CONTAINER", "TARGET") else PALETTE["purple"])
            cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), glow, max(1, thick - 1), cv2.LINE_AA)
            _blend_rect(img, (x1, y1), (x2, y2), color, 0.12)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        _corner_box(img, x1, y1, x2, y2, color, thickness=thick)
        conf = float(d.get("confidence", 0.0) or 0.0)
        text = f"{label}  {conf:.2f}" if conf > 0 else label
        if is_hl:
            text = f"{highlight[label]} | {text}"
        _pill(img, text, x1, y1 - 2, color, scale=0.42 * scale)

    # HUD
    if hud:
        hud_text = "   ".join(f"{k} {v}" if k else v for k, v in hud.items())
        (tw, th), _ = cv2.getTextSize(hud_text, _FONT, 0.5 * scale, 1)
        _blend_rect(img, (8, 8), (8 + tw + 40, 8 + th + 18), (25, 19, 11), 0.78)
        cv2.circle(img, (22, 8 + (th + 18) // 2), max(3, int(4 * scale)), hex_to_bgr(PALETTE["rose"]), -1, cv2.LINE_AA)
        cv2.putText(img, hud_text, (34, 8 + th + 8), _FONT, 0.5 * scale, hex_to_bgr(PALETTE["sky"]), 1, cv2.LINE_AA)
        cv2.line(img, (8, 8 + th + 18), (8 + tw + 40, 8 + th + 18), hex_to_bgr(PALETTE["violet"]), 1, cv2.LINE_AA)

    if caption:
        (tw, th), _ = cv2.getTextSize(caption, _FONT, 0.6 * scale, 1)
        y0 = H - th - 24
        _blend_rect(img, (0, y0), (W, H), (25, 15, 11), 0.82)
        cv2.line(img, (0, y0), (W, y0), hex_to_bgr(PALETTE["purple"]), 2, cv2.LINE_AA)
        cv2.putText(img, caption, (14, H - 12), _FONT, 0.6 * scale, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def rows_to_detections(rows) -> List[Dict]:
    """Convert tracks_df rows (DataFrame) into detection dicts for `draw_annotations`."""
    if rows is None or len(rows) == 0:
        return []
    cols = ["object_label", "class_name", "x1", "y1", "x2", "y2", "confidence"]
    return rows[cols].to_dict("records")
