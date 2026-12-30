"""
Stage 3b — Spatial-Temporal event extraction.

Transforms smoothed per-frame tracks into discrete, debounced semantic events:

    DETECTED · INTERACTION · MOVED · ZONE_CHANGED · CONTAINED · TAKEN_BY_PERSON
    DISAPPEARED · PERSON_EXITED      (UNUSUAL_EVENT rows are injected in Stage 5)

The signature piece is the **containment heuristic**: a camera cannot see through a
closed bag, so when a portable object vanishes we reason over its last 1.5 s of
history (recent movement / person interaction + proximity / IoU to a visible
container) to conclude that it went *inside* the backpack, or was carried away by a
person. Every event gets an annotated evidence keyframe.
"""
from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from config.settings import (
    CLASS_AR,
    CONTAINERS,
    INTERACTABLE,
    KEYFRAME_MAX_WIDTH,
    PORTABLE_OBJECTS,
    EventConfig,
)
from core.tracker import draw_annotations, rows_to_detections
from core.video_processor import fmt_ts, resize_max_width
from core.zones import ZoneManager, zone_ar

log = logging.getLogger("wthpd.events")

EVENT_COLUMNS = [
    "event_id", "timestamp_sec", "timestamp_str", "end_timestamp_sec", "event_type",
    "primary_object", "primary_class", "secondary_object", "zone", "location_summary",
    "confidence", "description_en", "description_ar", "keyframe_path", "is_anomaly",
    "anomaly_score", "anomaly_reason_en", "anomaly_reason_ar",
]

EVENT_PRIORITY = {
    "UNUSUAL_EVENT": 0, "CONTAINED": 1, "TAKEN_BY_PERSON": 2, "PERSON_EXITED": 3,
    "DISAPPEARED": 4, "MOVED": 5, "ZONE_CHANGED": 6, "INTERACTION": 7, "DETECTED": 8,
}


# --------------------------------------------------------------------------------------
# Bilingual naming helpers
# --------------------------------------------------------------------------------------
def label_class(label: str) -> str:
    return str(label).split("#")[0] if label else ""


def obj_ar(label: str) -> str:
    """'laptop#2' → 'اللابتوب (laptop#2)'."""
    if not label:
        return ""
    cls = label_class(label)
    return f"{CLASS_AR.get(cls, cls)} ({label})"


def ar_li(text: str) -> str:
    """Arabic preposition لـ ("to/for") glued correctly: 'الموبايل' → 'للموبايل'."""
    text = str(text or "")
    if text.startswith("ال"):
        return "لل" + text[2:]
    return "لـ" + text


def loc_ar(location: str) -> str:
    """Translate a location summary such as 'Inside backpack#3' or 'Desk Zone → Right Area'."""
    if not location:
        return ""
    if "→" in location:
        return " ← ".join(loc_ar(p.strip()) for p in location.split("→"))
    if location.startswith("Inside "):
        return f"داخل {obj_ar(location[7:])}"
    if location.startswith("Carried by "):
        return f"مع {obj_ar(location[11:])}"
    if location.startswith("Exited via "):
        return f"غادر عبر {zone_ar(location[11:])}"
    if location.startswith("Last seen in "):
        return f"آخر ظهور في {zone_ar(location[13:])}"
    return zone_ar(location)


def empty_events_df() -> pd.DataFrame:
    return pd.DataFrame(columns=EVENT_COLUMNS)


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------
def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def edge_gap(a: Sequence[float], b: Sequence[float]) -> float:
    """Shortest normalized distance between two boxes' edges (0 when they overlap)."""
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return float(math.hypot(dx, dy))


def _runs(mask: np.ndarray, ts: np.ndarray, max_gap: float) -> List[Tuple[int, int]]:
    """Contiguous True runs (index pairs, inclusive), tolerating time gaps <= max_gap."""
    runs: List[Tuple[int, int]] = []
    start = None
    last = None
    for i, m in enumerate(mask):
        if m:
            if start is None:
                start = i
            elif last is not None and ts[i] - ts[last] > max_gap:
                runs.append((start, last))
                start = i
            last = i
        elif start is not None and last is not None and ts[i] - ts[last] > max_gap:
            runs.append((start, last))
            start, last = None, None
    if start is not None and last is not None:
        runs.append((start, last))
    return runs


def _merge_runs(runs: List[Tuple[int, int]], ts: np.ndarray, cooldown: float) -> List[Tuple[int, int]]:
    """Debounce: merge runs that restart within `cooldown` seconds of the previous one."""
    merged: List[Tuple[int, int]] = []
    for r in runs:
        if merged and ts[r[0]] - ts[merged[-1][1]] <= cooldown:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)
    return merged


# --------------------------------------------------------------------------------------
# Track stitching (ByteTrack ID-switch repair)
# --------------------------------------------------------------------------------------
def stitch_tracks(tracks_df: pd.DataFrame, cfg: EventConfig) -> pd.DataFrame:
    """Merge a track that ends with a same-class track starting shortly after at the
    same place (typical ByteTrack ID switch after occlusion) so a single physical
    object does not produce spurious DISAPPEARED + DETECTED pairs."""
    if tracks_df is None or tracks_df.empty:
        return tracks_df
    g = tracks_df.sort_values("timestamp_sec").groupby("object_label")
    info = pd.DataFrame({
        "cls": g["class_name"].first(),
        "t0": g["timestamp_sec"].min(),
        "t1": g["timestamp_sec"].max(),
        "fx": g["cx_norm"].first(), "fy": g["cy_norm"].first(),
        "lx": g["cx_norm"].last(), "ly": g["cy_norm"].last(),
    })
    mapping: Dict[str, str] = {}
    for cls, sub in info.groupby("cls"):
        chains: List[Dict] = []
        for label, row in sub.sort_values("t0").iterrows():
            best, best_d = None, None
            for ch in chains:
                gap = row.t0 - ch["t1"]
                if 0 < gap <= cfg.stitch_max_gap_sec:
                    d = math.hypot(row.fx - ch["lx"], row.fy - ch["ly"])
                    if d <= cfg.stitch_max_dist and (best_d is None or d < best_d):
                        best, best_d = ch, d
            if best is not None:
                mapping[label] = best["root"]
                best.update(t1=row.t1, lx=row.lx, ly=row.ly)
            else:
                chains.append({"root": label, "t1": row.t1, "lx": row.lx, "ly": row.ly})
    if not mapping:
        return tracks_df
    out = tracks_df.copy()
    out["object_label"] = out["object_label"].map(lambda lb: mapping.get(lb, lb))
    out["track_id"] = out["object_label"].str.split("#").str[-1].astype(int)
    # Two fragments could share a frame after stitching; keep the most confident one.
    out = (out.sort_values("confidence", ascending=False)
              .drop_duplicates(["frame_idx", "object_label"])
              .sort_values(["frame_idx", "object_label"]).reset_index(drop=True))
    log.info("Stitched %d fragmented track(s)", len(mapping))
    return out


# --------------------------------------------------------------------------------------
# Keyframe exporter
# --------------------------------------------------------------------------------------
class KeyframeExporter:
    """Renders annotated evidence frames (object + target highlighted) to JPEG."""

    def __init__(self, frame_source, tracks_df: pd.DataFrame, zones: ZoneManager, out_dir: Path):
        self.source = frame_source
        self.zones = zones
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.by_frame: Dict[int, pd.DataFrame] = (
            {int(f): grp for f, grp in tracks_df.groupby("frame_idx")} if tracks_df is not None and not tracks_df.empty else {}
        )
        self.frames = np.array(sorted(self.by_frame)) if self.by_frame else np.array([], dtype=int)

    def nearest_frame(self, frame_idx: int) -> int:
        if self.frames.size == 0:
            return int(frame_idx)
        i = int(np.searchsorted(self.frames, frame_idx))
        cands = [self.frames[j] for j in (i - 1, i) if 0 <= j < self.frames.size]
        return int(min(cands, key=lambda f: abs(f - frame_idx)))

    def render(self, frame_idx: int, highlight: Optional[Dict[str, str]] = None,
               caption: Optional[str] = None) -> Optional[np.ndarray]:
        if self.source is None:
            return None
        fidx = self.nearest_frame(frame_idx)
        frame = self.source.get_frame(fidx)
        if frame is None:
            return None
        rows = self.by_frame.get(fidx)
        dets = rows_to_detections(rows)
        # Make sure highlighted objects are drawn even if they are absent on this frame
        # (e.g. a container that was momentarily missed) by borrowing their nearest box.
        img = draw_annotations(frame, dets, zones=self.zones.drawable, highlight=highlight,
                               caption=caption, dim_others=bool(highlight))
        return resize_max_width(img, KEYFRAME_MAX_WIDTH)

    def export(self, frame_idx: int, name: str, highlight: Optional[Dict[str, str]] = None,
               caption: Optional[str] = None) -> str:
        try:
            img = self.render(frame_idx, highlight, caption)
            if img is None:
                return ""
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
            path = self.out_dir / f"{safe}.jpg"
            cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            return str(path)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("keyframe export failed for %s: %s", name, exc)
            return ""


# --------------------------------------------------------------------------------------
# Event engine
# --------------------------------------------------------------------------------------
@dataclass
class _Track:
    label: str
    cls: str
    df: pd.DataFrame
    ts: np.ndarray = field(init=False)
    segments: List[Tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ts = self.df["timestamp_sec"].to_numpy(dtype=float)

    def box(self, i: int) -> Tuple[float, float, float, float]:
        r = self.df.iloc[i]
        return (r.nx1, r.ny1, r.nx2, r.ny2)


class EventEngine:
    """Stateful spatial-temporal event extractor (see module docstring)."""

    def __init__(
        self,
        cfg: Optional[EventConfig] = None,
        zone_manager: Optional[ZoneManager] = None,
        exporter: Optional[KeyframeExporter] = None,
        frame_width: int = 1280,
        frame_height: int = 720,
        video_duration: Optional[float] = None,
    ):
        self.cfg = cfg or EventConfig()
        self.zones = zone_manager or ZoneManager()
        self.exporter = exporter
        self.W, self.H = float(frame_width), float(frame_height)
        self.duration = video_duration
        self.events: List[Dict] = []
        self.tracks: Dict[str, _Track] = {}
        self.stable: List[str] = []
        self.object_states: Dict[str, Dict] = {}
        self.dt = 0.2

    # -- public -----------------------------------------------------------------------
    def run(self, tracks_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Dict], pd.DataFrame]:
        """Returns (events_df, object_states, cleaned tracks_df)."""
        self.events = []
        if tracks_df is None or tracks_df.empty:
            return empty_events_df(), {}, tracks_df
        df = stitch_tracks(tracks_df, self.cfg)
        df = self.zones.assign_df(df)
        self._prepare(df)
        self._detected()
        self._interactions()
        self._movements()
        self._zone_changes()
        self._disappearances()
        self._build_states()
        self._export_keyframes()
        events_df = self._to_df()
        return events_df, self.object_states, df

    # -- preparation ------------------------------------------------------------------
    def _prepare(self, df: pd.DataFrame) -> None:
        df = df.sort_values(["timestamp_sec", "object_label"]).copy()
        df["nx1"], df["ny1"] = df["x1"] / self.W, df["y1"] / self.H
        df["nx2"], df["ny2"] = df["x2"] / self.W, df["y2"] / self.H
        uniq_ts = np.unique(df["timestamp_sec"].to_numpy())
        self.dt = float(np.median(np.diff(uniq_ts))) if uniq_ts.size > 1 else 0.2
        self.t_end = float(max(self.duration or 0.0, uniq_ts.max() + self.dt))
        self.tracks = {}
        for label, sub in df.groupby("object_label", sort=False):
            tr = _Track(label=label, cls=str(sub["class_name"].iloc[0]), df=sub.reset_index(drop=True))
            gaps = np.where(np.diff(tr.ts) > self.cfg.containment_missing_sec)[0]
            starts = np.r_[0, gaps + 1]
            ends = np.r_[gaps, len(tr.ts) - 1]
            tr.segments = list(zip(starts.tolist(), ends.tolist()))
            self.tracks[label] = tr
        self.stable = [
            lb for lb, tr in self.tracks.items()
            if any(tr.ts[e] - tr.ts[s] + self.dt >= self.cfg.detected_min_sec for s, e in tr.segments)
        ]

    def _add(self, etype: str, ts: float, end_ts: float, primary: str, secondary: str, zone: str,
             location: str, conf: float, en: str, ar: str, frame_idx: int,
             highlight: Optional[Dict[str, str]] = None) -> Dict:
        ev = {
            "event_id": "", "timestamp_sec": round(float(ts), 2), "timestamp_str": fmt_ts(ts),
            "end_timestamp_sec": round(float(max(ts, end_ts)), 2), "event_type": etype,
            "primary_object": primary, "primary_class": label_class(primary),
            "secondary_object": secondary or "", "zone": zone or "Unknown",
            "location_summary": location or zone or "Unknown",
            "confidence": round(float(np.clip(conf, 0.05, 0.99)), 3),
            "description_en": en, "description_ar": ar, "keyframe_path": "",
            "is_anomaly": False, "anomaly_score": 0.0, "anomaly_reason_en": "", "anomaly_reason_ar": "",
            "_frame": int(frame_idx), "_highlight": highlight or {primary: "OBJECT"},
        }
        self.events.append(ev)
        return ev

    # -- 1. DETECTED ------------------------------------------------------------------
    def _detected(self) -> None:
        for lb in self.stable:
            tr = self.tracks[lb]
            for s, e in tr.segments:
                if tr.ts[e] - tr.ts[s] + self.dt >= self.cfg.detected_min_sec:
                    seg = tr.df.iloc[s:e + 1]
                    k = int(min(len(seg) - 1, max(0, round(self.cfg.detected_min_sec / max(self.dt, 1e-3)))))
                    r = seg.iloc[k]
                    zone = str(r.zone)
                    conf = float(seg["confidence"].iloc[: k + 1].mean())
                    self._add(
                        "DETECTED", tr.ts[s], tr.ts[s] + self.cfg.detected_min_sec, lb, "", zone, zone, conf,
                        f"{lb} detected in {zone} at {fmt_ts(tr.ts[s])}",
                        f"تم رصد {obj_ar(lb)} في {zone_ar(zone)} عند {fmt_ts(tr.ts[s])}",
                        int(r.frame_idx),
                    )
                    break  # one DETECTED per object; re-appearances are covered by other events

    # -- 2. INTERACTION ---------------------------------------------------------------
    def _interactions(self) -> None:
        persons = [lb for lb in self.stable if self.tracks[lb].cls == "person"]
        targets = [lb for lb in self.stable if self.tracks[lb].cls in INTERACTABLE]
        for p in persons:
            P = self.tracks[p].df.set_index("frame_idx")
            for o in targets:
                O = self.tracks[o].df.set_index("frame_idx")
                common = P.index.intersection(O.index)
                if len(common) == 0:
                    continue
                pp, oo = P.loc[common], O.loc[common]
                pb = pp[["nx1", "ny1", "nx2", "ny2"]].to_numpy()
                ob = oo[["nx1", "ny1", "nx2", "ny2"]].to_numpy()
                ts = oo["timestamp_sec"].to_numpy(dtype=float)
                near = np.array([
                    iou(a, b) > 0.0 or edge_gap(a, b) < self.cfg.interaction_gap for a, b in zip(pb, ob)
                ])
                runs = _runs(near, ts, max_gap=2.5 * self.dt)
                runs = [r for r in runs if ts[r[1]] - ts[r[0]] + self.dt >= self.cfg.interaction_min_sec]
                runs = _merge_runs(runs, ts, self.cfg.interaction_cooldown_sec)
                for s, e in runs:
                    dur = ts[e] - ts[s] + self.dt
                    mid = (s + e) // 2
                    zone = str(oo["zone"].iloc[mid])
                    conf = 0.5 * float((pp["confidence"].iloc[s:e + 1].mean() + oo["confidence"].iloc[s:e + 1].mean()) / 2) \
                        + 0.5 * min(1.0, dur / 3.0)
                    self._add(
                        "INTERACTION", ts[s], ts[e], o, p, zone, zone, conf,
                        f"{p} interacted with {o} for {dur:.1f}s in {zone} ({fmt_ts(ts[s])}–{fmt_ts(ts[e])})",
                        f"تفاعل {obj_ar(p)} مع {obj_ar(o)} لمدة {dur:.1f} ثانية في {zone_ar(zone)} ({fmt_ts(ts[s])}–{fmt_ts(ts[e])})",
                        int(common[mid]), {o: "OBJECT", p: "PERSON"},
                    )

    # -- 3. MOVED ---------------------------------------------------------------------
    def _movements(self) -> None:
        win = self.cfg.move_window_sec
        for lb in self.stable:
            tr = self.tracks[lb]
            if tr.cls in ("person", "desk"):
                continue
            ts = tr.ts
            xy = tr.df[["cx_norm", "cy_norm"]].to_numpy(dtype=float)
            j = np.searchsorted(ts, ts - win, side="left")
            span = ts - ts[j]
            disp = np.hypot(xy[:, 0] - xy[j, 0], xy[:, 1] - xy[j, 1])
            disp[span < 0.5 * win] = 0.0
            moving = disp > self.cfg.move_thresh
            runs = _runs(moving, ts, max_gap=max(0.6, 2.5 * self.dt))
            runs = _merge_runs(runs, ts, self.cfg.move_merge_gap_sec)
            for s, e in runs:
                s0 = int(np.searchsorted(ts, ts[s] - win, side="left"))
                total = float(np.hypot(*(xy[e] - xy[s0])))
                if total < self.cfg.move_thresh:
                    continue  # oscillation / jitter, not a real relocation
                path = float(np.sum(np.hypot(*np.diff(xy[s0:e + 1], axis=0).T))) if e > s0 else total
                z0, z1 = str(tr.df["zone"].iloc[s0]), str(tr.df["zone"].iloc[e])
                loc = z0 if z0 == z1 else f"{z0} → {z1}"
                conf = 0.6 * float(tr.df["confidence"].iloc[s0:e + 1].mean()) + 0.4 * min(1.0, total / (3 * self.cfg.move_thresh))
                where_en = f"within {z0}" if z0 == z1 else f"from {z0} to {z1}"
                where_ar = f"داخل {zone_ar(z0)}" if z0 == z1 else f"من {zone_ar(z0)} إلى {zone_ar(z1)}"
                ev = self._add(
                    "MOVED", ts[s0], ts[e], lb, "", z1, loc, conf,
                    f"{lb} moved {where_en} ({fmt_ts(ts[s0])}–{fmt_ts(ts[e])}, displacement {total:.2f}, path {path:.2f})",
                    f"تحرك {obj_ar(lb)} {where_ar} ({fmt_ts(ts[s0])}–{fmt_ts(ts[e])}، إزاحة {total:.2f})",
                    int(tr.df["frame_idx"].iloc[e]),
                )
                ev.update(_start_zone=z0, _end_zone=z1, _displacement=total, _path=path)

    # -- 4. ZONE_CHANGED --------------------------------------------------------------
    def _zone_changes(self) -> None:
        for lb in self.stable:
            tr = self.tracks[lb]
            if tr.cls == "desk":
                continue
            zones = tr.df["zone"].astype(str).to_numpy()
            ts = tr.ts
            current = zones[0]
            cand, cand_i = None, None
            last_ev: Optional[Dict] = None
            for i in range(1, len(zones)):
                z = zones[i]
                if z == current:
                    cand, cand_i = None, None
                    continue
                if z != cand:
                    cand, cand_i = z, i
                if cand_i is not None and ts[i] - ts[cand_i] + self.dt >= self.cfg.zone_stable_sec:
                    t_change = ts[cand_i]
                    if last_ev is not None and t_change - last_ev["end_timestamp_sec"] <= self.cfg.zone_cooldown_sec:
                        # Debounce: extend the previous change instead of spamming a new one.
                        origin = last_ev["_from"]
                        if origin == cand:
                            self.events.remove(last_ev)
                            last_ev = None
                        else:
                            self._fill_zone_event(last_ev, lb, origin, cand, last_ev["timestamp_sec"], t_change,
                                                  int(tr.df["frame_idx"].iloc[i]), float(tr.df["confidence"].iloc[cand_i:i + 1].mean()))
                    else:
                        last_ev = self._add("ZONE_CHANGED", t_change, t_change, lb, "", cand, "", 0.5, "", "",
                                            int(tr.df["frame_idx"].iloc[i]))
                        self._fill_zone_event(last_ev, lb, current, cand, t_change, t_change,
                                              int(tr.df["frame_idx"].iloc[i]), float(tr.df["confidence"].iloc[cand_i:i + 1].mean()))
                    current, cand, cand_i = cand, None, None

    def _fill_zone_event(self, ev: Dict, lb: str, z_from: str, z_to: str, t0: float, t1: float,
                         frame: int, conf: float) -> None:
        verb_en = f"left {z_from} → {z_to}" if z_from == "Desk Zone" else f"moved from {z_from} into {z_to}"
        ev.update(
            timestamp_sec=round(t0, 2), timestamp_str=fmt_ts(t0), end_timestamp_sec=round(t1, 2),
            zone=z_to, location_summary=f"{z_from} → {z_to}", confidence=round(float(np.clip(conf, 0.05, 0.99)), 3),
            description_en=f"{lb} {verb_en} at {fmt_ts(t0)}",
            description_ar=f"انتقل {obj_ar(lb)} من {zone_ar(z_from)} إلى {zone_ar(z_to)} عند {fmt_ts(t0)}",
            _frame=frame, _from=z_from, _to=z_to,
        )

    # -- 5/6. CONTAINED · TAKEN_BY_PERSON · DISAPPEARED · PERSON_EXITED ---------------
    def _recently_active(self, lb: str, t_last: float) -> bool:
        horizon = t_last - self.cfg.containment_activity_sec
        for ev in self.events:
            if ev["event_type"] in ("MOVED", "INTERACTION", "ZONE_CHANGED") and ev["primary_object"] == lb \
                    and ev["end_timestamp_sec"] >= horizon and ev["timestamp_sec"] <= t_last + 0.5:
                return True
        tr = self.tracks[lb]
        m = tr.ts >= t_last - self.cfg.containment_lookback_sec
        if m.sum() >= 2:
            xy = tr.df.loc[m, ["cx_norm", "cy_norm"]].to_numpy()
            if float(np.hypot(*(xy[-1] - xy[0]))) > 0.5 * self.cfg.move_thresh:
                return True
        return False

    def _proximity(self, lb: str, other: str, t_last: float, seg_end: int) -> Tuple[float, float]:
        """Max IoU / min edge gap between `lb` and `other` over the look-back window."""
        tr, ot = self.tracks[lb], self.tracks[other]
        lo = t_last - self.cfg.containment_lookback_sec
        a = tr.df[(tr.ts >= lo) & (tr.ts <= t_last)]
        b = ot.df[(ot.ts >= lo - 0.5) & (ot.ts <= t_last + 0.6)]
        if a.empty or b.empty:
            return 0.0, 1.0
        best_iou, best_gap = 0.0, 1.0
        bm = b.set_index("frame_idx")
        for _, r in a.iterrows():
            if r.frame_idx in bm.index:
                rb = bm.loc[r.frame_idx]
                if isinstance(rb, pd.DataFrame):
                    rb = rb.iloc[0]
            else:
                rb = b.iloc[int(np.argmin(np.abs(b["timestamp_sec"].to_numpy() - r.timestamp_sec)))]
            box_a = (r.nx1, r.ny1, r.nx2, r.ny2)
            box_b = (rb.nx1, rb.ny1, rb.nx2, rb.ny2)
            best_iou = max(best_iou, iou(box_a, box_b))
            best_gap = min(best_gap, edge_gap(box_a, box_b))
        return best_iou, best_gap

    def _disappearances(self) -> None:
        cfg = self.cfg
        for lb in self.stable:
            tr = self.tracks[lb]
            if tr.cls == "desk":
                continue
            for k, (s, e) in enumerate(tr.segments):
                t_last = float(tr.ts[e])
                nxt = tr.segments[k + 1][0] if k + 1 < len(tr.segments) else None
                gap = (tr.ts[nxt] - t_last) if nxt is not None else (self.t_end - t_last)
                if gap < cfg.containment_missing_sec:
                    continue
                if tr.ts[e] - tr.ts[s] + self.dt < cfg.detected_min_sec * 0.5:
                    continue  # too short a fragment to reason about
                r = tr.df.iloc[e]
                frame = int(r.frame_idx)
                zone = str(r.zone)
                conf_obj = float(tr.df["confidence"].iloc[max(s, e - 5):e + 1].mean())

                if tr.cls in PORTABLE_OBJECTS and self._handle_portable(lb, tr, t_last, e, frame, zone, conf_obj, gap):
                    continue
                if gap < cfg.disappear_sec:
                    continue
                if tr.cls == "person":
                    near_edge = (r.nx1 <= 0.02 or r.nx2 >= 0.98 or r.ny1 <= 0.01 or r.ny2 >= 0.99
                                 or r.cx_norm <= cfg.edge_margin or r.cx_norm >= 1 - cfg.edge_margin)
                    if near_edge or zone == "Entrance/Edge":
                        side = "left" if r.cx_norm < 0.5 else "right"
                        side_ar = "اليسار" if side == "left" else "اليمين"
                        edge_close = 1.0 - min(r.cx_norm, 1 - r.cx_norm) / 0.5
                        self._add(
                            "PERSON_EXITED", t_last, t_last + gap, lb, "", zone, f"Exited via {zone}",
                            0.65 + 0.3 * edge_close * conf_obj,
                            f"{lb} exited the scene at {fmt_ts(t_last)} via the {side} side ({zone})",
                            f"غادر {obj_ar(lb)} المشهد عند {fmt_ts(t_last)} من جهة {side_ar} ({zone_ar(zone)})",
                            frame,
                        )
                        continue
                self._add(
                    "DISAPPEARED", t_last, t_last + gap, lb, "", zone, f"Last seen in {zone}",
                    0.5 + 0.35 * min(1.0, gap / 5.0) * conf_obj + 0.1,
                    f"{lb} disappeared from view at {fmt_ts(t_last)} (last seen in {zone})",
                    f"اختفى {obj_ar(lb)} عن الكاميرا عند {fmt_ts(t_last)} (آخر ظهور في {zone_ar(zone)})",
                    frame,
                )

    def _handle_portable(self, lb: str, tr: _Track, t_last: float, e: int, frame: int, zone: str,
                         conf_obj: float, gap: float) -> bool:
        cfg = self.cfg
        active = self._recently_active(lb, t_last)
        if not active:
            return False
        # (a) Containment inside a visible container.
        best = None
        for c in self.stable:
            ct = self.tracks[c]
            if ct.cls not in CONTAINERS:
                continue
            if not np.any((ct.ts >= t_last - cfg.containment_lookback_sec - 0.5) & (ct.ts <= t_last + 0.6)):
                continue
            ov, gp = self._proximity(lb, c, t_last, e)
            if ov > cfg.containment_iou or gp < cfg.containment_dist:
                score = 2.0 * ov + (cfg.containment_dist - gp)
                if best is None or score > best[0]:
                    best = (score, c, ov, gp)
        if best is not None:
            _, c, ov, gp = best
            conf = 0.55 + 0.25 * min(1.0, ov / 0.2) + 0.15 * max(0.0, 1 - gp / cfg.containment_dist) + 0.04 * conf_obj
            ts_s = fmt_ts(t_last)
            self._add(
                "CONTAINED", t_last, t_last + min(gap, 5.0), lb, c, zone, f"Inside {c}", conf,
                f"The {tr.cls} ({lb}) was moved into the {label_class(c)} ({c}) at {ts_s}",
                f"تم وضع {obj_ar(lb)} داخل {obj_ar(c)} عند الدقيقة {ts_s}",
                frame, {lb: "OBJECT", c: "CONTAINER"},
            )
            return True
        # (b) Picked up / pocketed by a nearby person.
        best_p = None
        for p in self.stable:
            if self.tracks[p].cls != "person":
                continue
            pt = self.tracks[p]
            if not np.any((pt.ts >= t_last - cfg.containment_lookback_sec) & (pt.ts <= t_last + 0.6)):
                continue
            ov, gp = self._proximity(lb, p, t_last, e)
            if ov > 0.0 or gp < cfg.taken_person_gap:
                score = ov - gp
                if best_p is None or score > best_p[0]:
                    best_p = (score, p, ov, gp)
        if best_p is not None:
            _, p, ov, gp = best_p
            conf = 0.55 + 0.3 * max(0.0, 1 - gp / max(cfg.taken_person_gap, 1e-3)) * conf_obj + 0.05
            ts_s = fmt_ts(t_last)
            self._add(
                "TAKEN_BY_PERSON", t_last, t_last + min(gap, 5.0), lb, p, zone, f"Carried by {p}", conf,
                f"The {tr.cls} ({lb}) was picked up and carried/pocketed by {p} at {ts_s}",
                f"أخذ {obj_ar(p)} {obj_ar(lb)} معه (في الجيب أو باليد) عند {ts_s}",
                frame, {lb: "OBJECT", p: "TARGET"},
            )
            return True
        return False

    # -- states -----------------------------------------------------------------------
    def _build_states(self) -> None:
        terminal = ("CONTAINED", "TAKEN_BY_PERSON", "DISAPPEARED", "PERSON_EXITED")
        by_obj: Dict[str, List[Dict]] = defaultdict(list)
        for ev in self.events:
            by_obj[ev["primary_object"]].append(ev)
        self.object_states = {}
        for lb in self.stable:
            tr = self.tracks[lb]
            last = tr.df.iloc[-1]
            t_last = float(last.timestamp_sec)
            status, location, related = "visible", str(last.zone), ""
            term = [ev for ev in by_obj.get(lb, []) if ev["event_type"] in terminal and ev["timestamp_sec"] >= t_last - 0.01]
            if term:
                ev = term[-1]
                related = ev["secondary_object"]
                status = {"CONTAINED": "contained", "TAKEN_BY_PERSON": "taken", "DISAPPEARED": "disappeared",
                          "PERSON_EXITED": "exited"}[ev["event_type"]]
                location = ev["location_summary"]
            elif self.t_end - t_last >= self.cfg.containment_missing_sec:
                status, location = "disappeared", f"Last seen in {last.zone}"
            self.object_states[lb] = {
                "object_label": lb, "class_name": tr.cls, "status": status,
                "first_seen_sec": round(float(tr.ts[0]), 2), "first_seen_str": fmt_ts(tr.ts[0]),
                "last_seen_sec": round(t_last, 2), "last_seen_str": fmt_ts(t_last),
                "last_zone": str(last.zone), "last_location": location, "last_location_ar": loc_ar(location),
                "related_object": related, "last_frame_idx": int(last.frame_idx),
                "last_bbox": [float(last.nx1), float(last.ny1), float(last.nx2), float(last.ny2)],
                "first_zone": str(tr.df["zone"].iloc[0]),
            }

    # -- keyframes / output -----------------------------------------------------------
    def _export_keyframes(self) -> None:
        if self.exporter is None:
            return
        for i, ev in enumerate(self.events):
            sec = ev["secondary_object"]
            cap = f"{ev['event_type']} | {ev['primary_object']}" + (f" -> {sec}" if sec else "") + f" | {ev['timestamp_str']}"
            name = f"{i:04d}_{ev['event_type']}_{ev['primary_object']}_{ev['_frame']}"
            ev["keyframe_path"] = self.exporter.export(ev["_frame"], name, ev.get("_highlight"), cap)

    def _to_df(self) -> pd.DataFrame:
        if not self.events:
            return empty_events_df()
        df = pd.DataFrame(self.events)
        extra = [c for c in df.columns if c.startswith("_")]
        df = df.drop(columns=extra)
        return finalize_events(df)


def finalize_events(df: pd.DataFrame) -> pd.DataFrame:
    """Chronological sort (ties broken by semantic priority) + sequential event ids."""
    if df is None or df.empty:
        return empty_events_df()
    df = df.copy()
    for col in EVENT_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col not in ("is_anomaly", "anomaly_score", "confidence") else 0
    df["_prio"] = df["event_type"].map(EVENT_PRIORITY).fillna(9)
    df = df.sort_values(["timestamp_sec", "_prio"]).drop(columns="_prio").reset_index(drop=True)
    df["event_id"] = [f"E{i + 1:03d}" for i in range(len(df))]
    df["is_anomaly"] = df["is_anomaly"].fillna(False).astype(bool)
    df["anomaly_score"] = pd.to_numeric(df["anomaly_score"], errors="coerce").fillna(0.0)
    for c in ("secondary_object", "anomaly_reason_en", "anomaly_reason_ar", "keyframe_path"):
        df[c] = df[c].fillna("").astype(str)
    return df[EVENT_COLUMNS]
