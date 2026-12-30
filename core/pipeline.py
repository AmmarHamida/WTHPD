"""
End-to-end orchestrator (Stage 1 → 6) with two-level artifact caching.

* Inference cache  — `data/runs/<run_id>/` where run_id = SHA-256(video sample + size +
  inference config). Holds tracks.csv, annotated.mp4, background.jpg. YOLO never
  re-runs for the same video + preset.
* Analysis cache   — Stage 3–6 outputs (events, keyframes, anomaly windows, memory)
  keyed by `PipelineConfig.analysis_key()`. Switching the anomaly model or zones
  re-runs only these cheap stages (~1 s) from the cached tracks.

Both real videos (YOLO + ByteTrack) and the Interactive Room Demo (simulated tracks)
flow through exactly the same Stage 3–6 code.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from config.settings import RUNS_DIR, AnomalyConfig, PipelineConfig
from core.analytics import AnalyticsEngine
from core.anomaly_detector import AnomalyDetector
from core.demo_simulator import RoomDemoSimulator
from core.event_engine import EVENT_COLUMNS, EventEngine, KeyframeExporter, empty_events_df
from core.tracker import TRACK_COLUMNS, TrackStateManager, YoloByteTracker, draw_annotations
from core.video_processor import (
    CallableFrameSource,
    H264Writer,
    VideoFrameSource,
    compute_run_id,
    fmt_ts,
    iter_frames,
    median_background,
    probe_video,
    resize_max_width,
)
from core.visual_memory import VisualMemory
from core.zones import ZoneManager

log = logging.getLogger("wthpd.pipeline")

ProgressCB = Optional[Callable[[float, str], None]]


@dataclass
class PipelineResult:
    run_id: str
    run_dir: Path
    source: str  # "video" | "demo"
    meta: Dict
    config: PipelineConfig
    tracks_df: pd.DataFrame
    events_df: pd.DataFrame
    summary_df: pd.DataFrame
    windows_df: pd.DataFrame
    activity_df: pd.DataFrame
    object_states: Dict[str, Dict]
    narrative_en: str
    narrative_ar: str
    kpis: Dict
    anomaly_info: Dict
    zones: Dict
    annotated_video: str
    video_browser_compatible: bool
    background_path: str
    timings: Dict = field(default_factory=dict)
    cached: bool = False

    @property
    def analytics(self) -> AnalyticsEngine:
        return AnalyticsEngine(self.tracks_df, self.events_df, self.object_states, self.meta, self.windows_df,
                               self.config.anomaly_model)

    def report(self) -> Dict:
        return {
            "run_id": self.run_id, "source": self.source, "meta": self.meta, "config": self.config.to_dict(),
            "kpis": self.kpis, "narrative": {"en": self.narrative_en, "ar": self.narrative_ar},
            "anomaly": self.anomaly_info, "zones": self.zones, "object_states": self.object_states,
            "objects": self.summary_df.to_dict("records"),
            "events": self.events_df.to_dict("records"), "timings": self.timings,
        }


def _progress(cb: ProgressCB, frac: float, msg: str) -> None:
    if cb:
        try:
            cb(float(np.clip(frac, 0, 1)), msg)
        except Exception:  # pragma: no cover - UI callback must never kill the pipeline
            pass


# --------------------------------------------------------------------------------------
# Frame sources
# --------------------------------------------------------------------------------------
def demo_simulator_for(meta: Dict) -> RoomDemoSimulator:
    return RoomDemoSimulator(duration=float(meta.get("duration_sec", 60)), fps=float(meta.get("fps", 5)),
                             width=int(meta.get("width", 960)), height=int(meta.get("height", 540)))


def frame_source_for(source: str, meta: Dict):
    if source == "demo":
        sim = demo_simulator_for(meta)
        return CallableFrameSource(sim.render, sim.width, sim.height)
    return VideoFrameSource(meta["path"])


# --------------------------------------------------------------------------------------
# Stage 1–2
# --------------------------------------------------------------------------------------
def _track_video(video_path: str, cfg: PipelineConfig, run_dir: Path, cb: ProgressCB) -> Dict:
    meta = probe_video(video_path, cfg.target_fps)
    tracker = YoloByteTracker(cfg.model_name, cfg.imgsz, cfg.conf_thresh, cfg.all_classes)
    zones = ZoneManager(cfg.custom_zones)
    state = TrackStateManager(meta.width, meta.height, zones)
    eff_fps = meta.effective_fps
    total = max(1, meta.frame_count // meta.stride)
    bg_every = max(1, total // 15)
    bg_frames: List[np.ndarray] = []
    out_path = run_dir / "annotated.mp4"
    t0 = time.perf_counter()
    with H264Writer(out_path, eff_fps) as writer:
        for k, (fidx, ts, frame) in enumerate(iter_frames(video_path, meta.stride)):
            dets = tracker.track(frame)
            recs = state.update(fidx, ts, dets)
            if k % bg_every == 0 and len(bg_frames) < 15:
                bg_frames.append(resize_max_width(frame, cfg.max_output_width))
            hud = {"WTHPD?": "REC", "": f"{fmt_ts(ts)}  F{fidx}  OBJ {len(recs)}  {eff_fps:.0f}FPS {tracker.device.upper()}"}
            img = draw_annotations(frame, recs, zones.drawable, state.trails_for(r["object_label"] for r in recs), hud)
            writer.write(resize_max_width(img, cfg.max_output_width))
            if k % 5 == 0:
                el = time.perf_counter() - t0
                rate = (k + 1) / max(el, 1e-6)
                _progress(cb, 0.05 + 0.75 * (k + 1) / total,
                          f"Stage 1–2 · YOLO+ByteTrack frame {k + 1}/{total} · {rate:.1f} fps on {tracker.device}")
        browser_ok = writer.browser_compatible
    tracks = pd.DataFrame(state.records, columns=TRACK_COLUMNS)
    tracks.to_csv(run_dir / "tracks.csv", index=False)
    bg = median_background(bg_frames)
    if bg is not None:
        cv2.imwrite(str(run_dir / "background.jpg"), bg, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    m = meta.to_dict()
    m.update(model=tracker.model_name, device=tracker.device, tracking_sec=round(time.perf_counter() - t0, 2),
             browser_compatible=browser_ok, writer=writer.backend)
    return m


def _track_demo(cfg: PipelineConfig, run_dir: Path, cb: ProgressCB) -> Dict:
    sim = RoomDemoSimulator()
    zones = ZoneManager(cfg.custom_zones)
    state = TrackStateManager(sim.width, sim.height, zones)
    t0 = time.perf_counter()
    with H264Writer(run_dir / "annotated.mp4", sim.fps) as writer:
        for f in range(sim.frame_count):
            ts = sim.ts(f)
            recs = state.update(f, ts, sim.detections(f))
            hud = {"WTHPD?": "DEMO", "": f"{fmt_ts(ts)}  F{f}  OBJ {len(recs)}  {sim.fps:.0f}FPS SIM-TRACKS"}
            img = draw_annotations(sim.render(f), recs, zones.drawable,
                                   state.trails_for(r["object_label"] for r in recs), hud)
            writer.write(img)
            if f % 15 == 0:
                _progress(cb, 0.05 + 0.6 * f / sim.frame_count, f"Demo · simulating tracks & rendering frame {f}/{sim.frame_count}")
        browser_ok = writer.browser_compatible
    pd.DataFrame(state.records, columns=TRACK_COLUMNS).to_csv(run_dir / "tracks.csv", index=False)
    cv2.imwrite(str(run_dir / "background.jpg"), sim.background(), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    m = sim.meta_dict()
    m.update(model="simulated-tracks", device="cpu", tracking_sec=round(time.perf_counter() - t0, 2),
             browser_compatible=browser_ok, writer=writer.backend)
    return m


# --------------------------------------------------------------------------------------
# Stage 3–6
# --------------------------------------------------------------------------------------
def _analyze(run_dir: Path, source: str, meta: Dict, cfg: PipelineConfig, cb: ProgressCB) -> Dict:
    timings: Dict[str, float] = {}
    tracks = pd.read_csv(run_dir / "tracks.csv")
    W, H = int(meta["width"]), int(meta["height"])
    duration = float(meta.get("duration_sec") or (tracks["timestamp_sec"].max() if not tracks.empty else 0))

    t = time.perf_counter()
    _progress(cb, 0.82, "Stage 3 · spatial-temporal events & containment reasoning")
    zones = ZoneManager(cfg.custom_zones)
    zones.finalize_from_tracks(tracks, W, H)
    kf_dir = run_dir / "keyframes"
    shutil.rmtree(kf_dir, ignore_errors=True)
    src = frame_source_for(source, meta)
    exporter = KeyframeExporter(src, tracks, zones, kf_dir)
    engine = EventEngine(cfg.event_config(), zones, exporter, W, H, duration)
    events, states, tracks_clean = engine.run(tracks)
    if hasattr(src, "close"):
        src.close()
    timings["stage3_events"] = round(time.perf_counter() - t, 3)

    t = time.perf_counter()
    _progress(cb, 0.9, f"Stage 5 · anomaly detection ({cfg.anomaly_model})")
    det = AnomalyDetector(AnomalyConfig(), cfg.anomaly_model)
    events, windows, a_info = det.run(tracks_clean, events, duration, list(states.keys()))
    timings["stage5_anomaly"] = round(time.perf_counter() - t, 3)

    t = time.perf_counter()
    _progress(cb, 0.94, "Stage 4 · analytics & bilingual narrative")
    an = AnalyticsEngine(tracks_clean, events, states, meta, windows, cfg.anomaly_model)
    summary = an.object_summary()
    activity = an.activity_over_time()
    nar_en, nar_ar = an.executive_narrative()
    kpis = an.kpis()
    timings["stage4_analytics"] = round(time.perf_counter() - t, 3)

    t = time.perf_counter()
    _progress(cb, 0.97, "Stage 6 · visual memory (SQLite + vector index)")
    mem = VisualMemory(run_dir).build(events, summary, windows, states)
    timings["stage6_memory"] = round(time.perf_counter() - t, 3)

    # Persist (keyframe paths stored relative to the run dir for portability).
    ev_disk = events.copy()
    ev_disk["keyframe_path"] = ev_disk["keyframe_path"].map(lambda p: _rel(p, run_dir))
    ev_disk.to_csv(run_dir / "events.csv", index=False)
    tracks_clean.to_csv(run_dir / "tracks_clean.csv", index=False)
    summary.to_csv(run_dir / "object_summary.csv", index=False)
    windows.to_csv(run_dir / "anomaly_windows.csv", index=False)
    activity.to_csv(run_dir / "activity.csv", index=False)
    analysis = {
        "analysis_key": cfg.analysis_key(), "object_states": states, "narrative_en": nar_en, "narrative_ar": nar_ar,
        "kpis": kpis, "anomaly_info": a_info, "zones": zones.to_dict(), "timings": timings,
        "memory_backend": mem.backend,
    }
    (run_dir / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return analysis


def _rel(p: str, run_dir: Path) -> str:
    if not p:
        return ""
    try:
        return str(Path(p).resolve().relative_to(run_dir.resolve()))
    except ValueError:
        return p


def _abs(p, run_dir: Path) -> str:
    if not isinstance(p, str) or not p:
        return ""
    pp = Path(p)
    return str(pp if pp.is_absolute() else (run_dir / pp))


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def load_run(run_dir: Path) -> Optional[PipelineResult]:
    run_dir = Path(run_dir)
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    try:
        cfg = PipelineConfig.from_dict(manifest.get("config"))
        tracks = pd.read_csv(run_dir / "tracks_clean.csv")
        events = pd.read_csv(run_dir / "events.csv", keep_default_na=False)
        if events.empty:
            events = empty_events_df()
        events["keyframe_path"] = events["keyframe_path"].map(lambda p: _abs(p, run_dir))
        for c in ("timestamp_sec", "end_timestamp_sec", "confidence", "anomaly_score"):
            events[c] = pd.to_numeric(events[c], errors="coerce").fillna(0.0)
        events["is_anomaly"] = events["is_anomaly"].astype(str).str.lower().isin(["true", "1"])
        events = events[EVENT_COLUMNS]
        summary = pd.read_csv(run_dir / "object_summary.csv", keep_default_na=False)
        windows = pd.read_csv(run_dir / "anomaly_windows.csv", keep_default_na=False)
        if "is_anomaly" in windows:
            windows["is_anomaly"] = windows["is_anomaly"].astype(str).str.lower().isin(["true", "1"])
        activity = pd.read_csv(run_dir / "activity.csv")
        meta = manifest["meta"]
        bg = run_dir / "background.jpg"
        return PipelineResult(
            run_id=manifest["run_id"], run_dir=run_dir, source=manifest["source"], meta=meta, config=cfg,
            tracks_df=tracks, events_df=events, summary_df=summary, windows_df=windows, activity_df=activity,
            object_states=analysis["object_states"], narrative_en=analysis["narrative_en"],
            narrative_ar=analysis["narrative_ar"], kpis=analysis["kpis"], anomaly_info=analysis["anomaly_info"],
            zones=analysis["zones"], annotated_video=str(run_dir / "annotated.mp4"),
            video_browser_compatible=bool(meta.get("browser_compatible", True)),
            background_path=str(bg) if bg.exists() else "", timings=analysis.get("timings", {}), cached=True,
        )
    except Exception as exc:  # pragma: no cover - corrupted cache
        log.warning("Failed to load cached run %s: %s", run_dir, exc)
        return None


def _finish(run_dir: Path, run_id: str, source: str, meta: Dict, cfg: PipelineConfig, cb: ProgressCB,
            timings: Dict) -> PipelineResult:
    manifest_path = run_dir / "manifest.json"
    manifest = {"run_id": run_id, "source": source, "meta": meta, "config": cfg.to_dict(), "created": time.time()}
    analysis_path = run_dir / "analysis.json"
    need = True
    if analysis_path.exists():
        try:
            need = json.loads(analysis_path.read_text(encoding="utf-8")).get("analysis_key") != cfg.analysis_key()
        except Exception:
            need = True
    if need or not (run_dir / "events.csv").exists():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        _analyze(run_dir, source, meta, cfg, cb)
    else:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        old["config"] = cfg.to_dict()
        manifest_path.write_text(json.dumps(old, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    res = load_run(run_dir)
    if res is None:
        raise RuntimeError(f"Run {run_id} could not be loaded after processing")
    res.cached = not need and timings.get("cached_inference", False)
    res.timings.update(timings)
    _progress(cb, 1.0, "Done — all stages complete")
    return res


def run_video_pipeline(video_path: str, cfg: Optional[PipelineConfig] = None, cb: ProgressCB = None,
                       runs_dir: Path = RUNS_DIR, force: bool = False) -> PipelineResult:
    cfg = cfg or PipelineConfig()
    run_id = compute_run_id(video_path, cfg.inference_key())
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    timings: Dict = {}
    manifest_path = run_dir / "manifest.json"
    cached = (run_dir / "tracks.csv").exists() and manifest_path.exists() and not force
    if cached:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))["meta"]
        _progress(cb, 0.8, "Cache hit — reusing YOLO + ByteTrack tracks (no re-inference)")
        timings["cached_inference"] = True
    else:
        _progress(cb, 0.02, "Stage 1 · probing video & loading YOLO on CPU")
        t = time.perf_counter()
        meta = _track_video(str(video_path), cfg, run_dir, cb)
        timings["stage12_tracking"] = round(time.perf_counter() - t, 2)
        (run_dir / "analysis.json").unlink(missing_ok=True)
    return _finish(run_dir, run_id, "video", meta, cfg, cb, timings)


def run_demo_pipeline(cfg: Optional[PipelineConfig] = None, cb: ProgressCB = None,
                      runs_dir: Path = RUNS_DIR, force: bool = False) -> PipelineResult:
    cfg = cfg or PipelineConfig()
    run_id = "demo-room-v1"
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    timings: Dict = {}
    if (run_dir / "tracks.csv").exists() and (run_dir / "manifest.json").exists() and not force:
        meta = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["meta"]
        _progress(cb, 0.7, "Cache hit — reusing simulated room tracks")
        timings["cached_inference"] = True
    else:
        t = time.perf_counter()
        meta = _track_demo(cfg, run_dir, cb)
        timings["stage12_tracking"] = round(time.perf_counter() - t, 2)
        (run_dir / "analysis.json").unlink(missing_ok=True)
    return _finish(run_dir, run_id, "demo", meta, cfg, cb, timings)


def reanalyze(result: PipelineResult, cfg: PipelineConfig, cb: ProgressCB = None) -> PipelineResult:
    """Re-run Stage 3–6 only (e.g. anomaly model switched) from cached tracks."""
    return _finish(result.run_dir, result.run_id, result.source, result.meta, cfg, cb, {"cached_inference": True})


def build_memory(result: PipelineResult) -> VisualMemory:
    return VisualMemory(result.run_dir).build(result.events_df, result.summary_df, result.windows_df, result.object_states)


def list_runs(runs_dir: Path = RUNS_DIR) -> List[Dict]:
    out = []
    for d in sorted(Path(runs_dir).glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            m = json.loads(d.read_text(encoding="utf-8"))
            out.append({"run_id": m["run_id"], "source": m["source"], "path": str(d.parent),
                        "duration": m["meta"].get("duration_str", ""), "created": m.get("created", 0)})
        except Exception:
            continue
    return out
