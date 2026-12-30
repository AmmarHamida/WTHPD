"""
Stage 1 — Video ingestion.

* Metadata probing (fps, size, duration) with OpenCV.
* Content-hash run ids for artifact caching (SHA-256 of a byte sample + size + config).
* Dynamic frame-stride generator (`stride = max(1, round(native_fps / target_fps))`).
* Browser-compatible H.264 writer (imageio-ffmpeg, libx264 / yuv420p) with an
  OpenCV fallback so a missing codec never crashes the pipeline.
* Random-access frame sources (real video + synthetic demo) used by the keyframe
  exporter and the UI frame inspector.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, Optional, Protocol, Tuple

import cv2
import numpy as np

log = logging.getLogger("wthpd.video")

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
_HASH_SAMPLE_BYTES = 2 * 1024 * 1024


def fmt_ts(seconds: float) -> str:
    """Format seconds as MM:SS (hours roll into minutes for long videos)."""
    try:
        seconds = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return "00:00"
    total = int(round(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def parse_ts(ts: str) -> Optional[float]:
    """Parse 'MM:SS' or 'HH:MM:SS' back to seconds."""
    try:
        parts = [float(p) for p in str(ts).strip().split(":")]
    except ValueError:
        return None
    if not parts:
        return None
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


@dataclass
class VideoMeta:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float
    stride: int = 1
    target_fps: float = 5.0

    @property
    def effective_fps(self) -> float:
        return self.fps / max(1, self.stride)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["effective_fps"] = self.effective_fps
        d["duration_str"] = fmt_ts(self.duration_sec)
        return d


def compute_stride(native_fps: float, target_fps: float) -> int:
    if not native_fps or native_fps <= 0 or not target_fps or target_fps <= 0:
        return 1
    return max(1, int(round(native_fps / target_fps)))


def probe_video(path: str | os.PathLike, target_fps: float = 5.0) -> VideoMeta:
    """Read container metadata. Falls back to counting frames when the header lies."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 1e-3 or fps > 240:
            fps = 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w <= 0 or h <= 0:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Video has no decodable frames")
            h, w = frame.shape[:2]
        if n <= 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            n = 0
            while cap.grab():
                n += 1
    finally:
        cap.release()
    stride = compute_stride(fps, target_fps)
    return VideoMeta(
        path=str(path), fps=fps, frame_count=n, width=w, height=h,
        duration_sec=n / fps if fps else 0.0, stride=stride, target_fps=float(target_fps),
    )


def compute_run_id(video_path: str | os.PathLike, config: Dict) -> str:
    """SHA-256 of (head+tail byte sample + file size + pipeline config)."""
    p = Path(video_path)
    size = p.stat().st_size
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(_HASH_SAMPLE_BYTES))
        if size > 2 * _HASH_SAMPLE_BYTES:
            f.seek(size - _HASH_SAMPLE_BYTES)
            h.update(f.read(_HASH_SAMPLE_BYTES))
    h.update(str(size).encode())
    h.update(json.dumps(config, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def save_upload(data: bytes, original_name: str, uploads_dir: Path) -> Path:
    """Persist an uploaded video under a content-addressed file name."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(original_name).suffix.lower() or ".mp4"
    if ext not in VIDEO_EXTENSIONS:
        ext = ".mp4"
    out = uploads_dir / f"{hash_bytes(data)}{ext}"
    if not out.exists() or out.stat().st_size != len(data):
        out.write_bytes(data)
    return out


def iter_frames(
    path: str | os.PathLike, stride: int, max_frames: Optional[int] = None
) -> Iterator[Tuple[int, float, np.ndarray]]:
    """Yield (frame_idx, timestamp_sec, BGR frame) every `stride` frames.

    Skipped frames are only `grab()`-ed (no decode/convert) which keeps CPU usage low.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not np.isfinite(fps) or fps <= 1e-3 or fps > 240:
        fps = 25.0
    idx = 0
    yielded = 0
    try:
        while True:
            if idx % stride == 0:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                yield idx, idx / fps, frame
                yielded += 1
                if max_frames and yielded >= max_frames:
                    break
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()


def resize_max_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if max_width and w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, int(round(h * scale)) // 2 * 2), interpolation=cv2.INTER_AREA)
    return frame


class H264Writer:
    """Browser-playable MP4 writer.

    Primary path: imageio-ffmpeg (libx264, yuv420p, macro_block_size=None).
    Fallback: OpenCV (avc1 → mp4v). `browser_compatible` tells the UI whether
    `st.video` will play it or whether the frame-slider fallback should be preferred.
    """

    def __init__(self, path: str | os.PathLike, fps: float):
        self.path = str(path)
        self.fps = max(1.0, float(fps))
        self._writer = None
        self._cv_writer: Optional[cv2.VideoWriter] = None
        self.browser_compatible = False
        self.frames_written = 0
        self.backend = "none"

    def _open(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        try:
            import imageio.v2 as imageio  # noqa: WPS433

            self._writer = imageio.get_writer(
                self.path, fps=self.fps, codec="libx264", pixelformat="yuv420p",
                macro_block_size=None, quality=7, ffmpeg_log_level="error",
                output_params=["-movflags", "+faststart", "-preset", "veryfast"],
            )
            self.browser_compatible = True
            self.backend = "imageio-ffmpeg/libx264"
            return
        except Exception as exc:  # pragma: no cover - depends on host ffmpeg
            log.warning("imageio H.264 writer unavailable (%s) — falling back to OpenCV", exc)
            self._writer = None
        for fourcc, compat in (("avc1", True), ("mp4v", False)):
            vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*fourcc), self.fps, (w, h))
            if vw.isOpened():
                self._cv_writer = vw
                self.browser_compatible = compat
                self.backend = f"opencv/{fourcc}"
                return
        raise RuntimeError("No usable video writer backend found")

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._writer is None and self._cv_writer is None:
            self._open(frame_bgr)
        if self._writer is not None:
            self._writer.append_data(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)
        self.frames_written += 1

    def close(self) -> None:
        try:
            if self._writer is not None:
                self._writer.close()
            if self._cv_writer is not None:
                self._cv_writer.release()
        finally:
            self._writer = None
            self._cv_writer = None

    def __enter__(self) -> "H264Writer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------------------
# Random-access frame sources
# --------------------------------------------------------------------------------------
class FrameSource(Protocol):
    width: int
    height: int

    def get_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        ...


class VideoFrameSource:
    """Seekable access to the original video (used for keyframes & the inspector)."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        self._cap: Optional[cv2.VideoCapture] = None
        self._pos = -1
        meta = probe_video(self.path)
        self.width, self.height = meta.width, meta.height
        self.frame_count = meta.frame_count

    def _ensure(self) -> cv2.VideoCapture:
        if self._cap is None or not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self.path)
            self._pos = -1
        return self._cap

    def get_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        cap = self._ensure()
        frame_idx = int(max(0, min(frame_idx, max(0, self.frame_count - 1))))
        # Sequential reads are much cheaper than seeks; seek only when needed.
        if frame_idx != self._pos + 1:
            if 0 < frame_idx - self._pos <= 8:
                while self._pos + 1 < frame_idx:
                    cap.grab()
                    self._pos += 1
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            self._pos = -1
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                return None
        self._pos = frame_idx
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class CallableFrameSource:
    """Adapter turning a render function into a FrameSource (used by the demo)."""

    def __init__(self, fn: Callable[[int], np.ndarray], width: int, height: int):
        self._fn = fn
        self.width, self.height = width, height

    def get_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        try:
            return self._fn(int(frame_idx))
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("frame render failed: %s", exc)
            return None


def median_background(frames: list[np.ndarray]) -> Optional[np.ndarray]:
    """Clean 'empty room' plate: per-pixel median of evenly sampled frames."""
    if not frames:
        return None
    if len(frames) < 3:
        return frames[0]
    h, w = frames[0].shape[:2]
    stack = np.stack([cv2.resize(f, (w, h)) for f in frames], axis=0)
    return np.median(stack, axis=0).astype(np.uint8)
