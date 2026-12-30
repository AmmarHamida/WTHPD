"""
Stage 4 — Structured data analytics.

Produces clean DataFrames / dictionaries consumed both by the dashboard charts and by
the LLM context builder: object summary, activity-over-time, 2D occupancy heatmap,
trajectories, pairwise interaction matrix, KPIs and a bilingual executive narrative.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from config.settings import CLASS_AR, PORTABLE_OBJECTS
from core.event_engine import label_class, loc_ar, obj_ar
from core.video_processor import fmt_ts
from core.zones import zone_ar

SUMMARY_COLUMNS = [
    "object_label", "class_name", "first_seen", "last_seen", "first_seen_sec", "last_seen_sec",
    "status", "last_known_location", "last_known_location_ar", "total_distance_norm", "max_velocity",
    "total_events", "interaction_count", "mean_confidence",
]

JITTER_DEADBAND = 0.006  # normalized per-sample step below which motion is treated as detector jitter

KEY_EVENT_TYPES = ("MOVED", "CONTAINED", "TAKEN_BY_PERSON", "DISAPPEARED", "PERSON_EXITED")


class AnalyticsEngine:
    def __init__(self, tracks_df: pd.DataFrame, events_df: pd.DataFrame, object_states: Dict[str, Dict],
                 meta: Dict, windows_df: Optional[pd.DataFrame] = None, anomaly_model: str = "isolation_forest"):
        self.tracks = tracks_df if tracks_df is not None else pd.DataFrame()
        self.events = events_df if events_df is not None else pd.DataFrame()
        self.states = object_states or {}
        self.meta = meta or {}
        self.windows = windows_df
        self.anomaly_model = anomaly_model
        self.stable_tracks = (
            self.tracks[self.tracks["object_label"].isin(self.states.keys())]
            if not self.tracks.empty else self.tracks
        )

    # ------------------------------------------------------------------ summary
    def object_summary(self) -> pd.DataFrame:
        rows: List[Dict] = []
        ev = self.events
        for label, st in self.states.items():
            tr = self.stable_tracks[self.stable_tracks["object_label"] == label].sort_values("timestamp_sec")
            if tr.empty:
                continue
            xy = tr[["cx_norm", "cy_norm"]].to_numpy()
            if len(xy) > 1:
                steps = np.hypot(*np.diff(xy, axis=0).T)
                steps[steps < JITTER_DEADBAND] = 0.0  # residual bbox flicker is not movement
                dist = float(steps.sum())
            else:
                dist = 0.0
            if not ev.empty:
                mine = ev[(ev["primary_object"] == label) | (ev["secondary_object"] == label)]
                inter = int((mine["event_type"] == "INTERACTION").sum())
                total = int(len(mine))
            else:
                inter, total = 0, 0
            rows.append({
                "object_label": label, "class_name": st["class_name"],
                "first_seen": st["first_seen_str"], "last_seen": st["last_seen_str"],
                "first_seen_sec": st["first_seen_sec"], "last_seen_sec": st["last_seen_sec"],
                "status": st["status"], "last_known_location": st["last_location"],
                "last_known_location_ar": st.get("last_location_ar") or loc_ar(st["last_location"]),
                "total_distance_norm": round(dist, 4),
                "max_velocity": round(float(tr["velocity_norm"].max()), 4),
                "total_events": total, "interaction_count": inter,
                "mean_confidence": round(float(tr["confidence"].mean()), 3),
            })
        if not rows:
            return pd.DataFrame(columns=SUMMARY_COLUMNS)
        return pd.DataFrame(rows)[SUMMARY_COLUMNS].sort_values("first_seen_sec").reset_index(drop=True)

    # ------------------------------------------------------------------ time series
    def activity_over_time(self, bin_sec: float = 5.0) -> pd.DataFrame:
        dur = float(self.meta.get("duration_sec") or (self.tracks["timestamp_sec"].max() if not self.tracks.empty else 0))
        n_bins = max(1, int(np.ceil(max(dur, 1e-6) / bin_sec)))
        edges = np.arange(n_bins + 1) * bin_sec
        out = pd.DataFrame({"bin_start": edges[:-1]})
        out["bin_label"] = [f"{fmt_ts(a)}–{fmt_ts(a + bin_sec)}" for a in out["bin_start"]]
        out["bin_mid"] = out["bin_start"] + bin_sec / 2
        if not self.stable_tracks.empty:
            t = self.stable_tracks
            b = np.clip((t["timestamp_sec"] // bin_sec).astype(int), 0, n_bins - 1)
            g = t.assign(_b=b).groupby("_b")
            out["active_objects"] = g["object_label"].nunique().reindex(range(n_bins), fill_value=0).to_numpy()
            out["movement_intensity"] = g["velocity_norm"].mean().reindex(range(n_bins), fill_value=0).round(4).to_numpy()
        else:
            out["active_objects"], out["movement_intensity"] = 0, 0.0
        if not self.events.empty:
            e = self.events[self.events["event_type"] != "DETECTED"]
            b = np.clip((e["timestamp_sec"] // bin_sec).astype(int), 0, n_bins - 1)
            out["event_count"] = b.value_counts().reindex(range(n_bins), fill_value=0).to_numpy()
        else:
            out["event_count"] = 0
        return out

    # ------------------------------------------------------------------ spatial
    def heatmap(self, grid_w: int = 96, grid_h: int = 54, sigma: float = 2.2,
                exclude_static: bool = True) -> np.ndarray:
        """Gaussian-smoothed 2D occupancy histogram in normalized image space (rows = y)."""
        t = self.stable_tracks
        if t.empty:
            return np.zeros((grid_h, grid_w))
        if exclude_static:
            t = t[~t["class_name"].isin(["desk"])]
        h, _, _ = np.histogram2d(t["cy_norm"].clip(0, 0.9999), t["cx_norm"].clip(0, 0.9999),
                                 bins=[grid_h, grid_w], range=[[0, 1], [0, 1]])
        # Weight by motion so dynamic regions pop out while static objects stay visible.
        if "velocity_norm" in t:
            hv, _, _ = np.histogram2d(t["cy_norm"].clip(0, 0.9999), t["cx_norm"].clip(0, 0.9999),
                                      bins=[grid_h, grid_w], range=[[0, 1], [0, 1]],
                                      weights=t["velocity_norm"].clip(0, 1.0))
            h = h / max(h.max(), 1e-9) + 1.5 * hv / max(hv.max(), 1e-9)
        h = gaussian_filter(h, sigma=sigma)
        return h / h.max() if h.max() > 0 else h

    def trajectories(self, max_points: int = 400) -> Dict[str, pd.DataFrame]:
        out: Dict[str, pd.DataFrame] = {}
        t = self.stable_tracks
        if t.empty:
            return out
        for label, sub in t.sort_values("timestamp_sec").groupby("object_label"):
            if label_class(label) == "desk":
                continue
            step = max(1, len(sub) // max_points)
            out[label] = sub.iloc[::step][["timestamp_sec", "timestamp_str", "cx_norm", "cy_norm", "zone"]].reset_index(drop=True)
        return out

    def interaction_matrix(self) -> Tuple[List[str], np.ndarray, np.ndarray]:
        labels = [lb for lb in self.states if label_class(lb) != "desk"]
        idx = {lb: i for i, lb in enumerate(labels)}
        counts = np.zeros((len(labels), len(labels)))
        durs = np.zeros_like(counts)
        if self.events.empty:
            return labels, counts, durs
        pairs = self.events[self.events["event_type"].isin(["INTERACTION", "CONTAINED", "TAKEN_BY_PERSON"])]
        for _, r in pairs.iterrows():
            a, b = r["primary_object"], r["secondary_object"]
            if a in idx and b in idx:
                d = float(r["end_timestamp_sec"]) - float(r["timestamp_sec"])
                for i, j in ((idx[a], idx[b]), (idx[b], idx[a])):
                    counts[i, j] += 1
                    durs[i, j] += max(d, 0.0)
        return labels, counts, durs

    # ------------------------------------------------------------------ KPIs & narrative
    def most_active_object(self) -> str:
        s = self.object_summary()
        if s.empty:
            return "—"
        s = s[~s["class_name"].isin(["desk"])]
        if s.empty:
            return "—"
        nonperson = s[s["class_name"] != "person"]
        pool = nonperson if not nonperson.empty and nonperson["total_distance_norm"].max() > 0.02 else s
        score = pool["total_distance_norm"] / max(pool["total_distance_norm"].max(), 1e-9) + \
            pool["total_events"] / max(pool["total_events"].max(), 1)
        return str(pool.loc[score.idxmax(), "object_label"])

    def kpis(self) -> Dict:
        ev = self.events
        n_unusual = int((ev["event_type"] == "UNUSUAL_EVENT").sum()) if not ev.empty else 0
        return {
            "duration_str": self.meta.get("duration_str", fmt_ts(self.meta.get("duration_sec", 0))),
            "duration_sec": float(self.meta.get("duration_sec", 0) or 0),
            "processed_fps": round(float(self.meta.get("effective_fps", 0) or 0), 2),
            "native_fps": round(float(self.meta.get("fps", 0) or 0), 2),
            "unique_objects": len(self.states),
            "events": int(len(ev[ev["event_type"] != "UNUSUAL_EVENT"])) if not ev.empty else 0,
            "unusual": n_unusual,
            "most_active": self.most_active_object(),
        }

    def executive_narrative(self) -> Tuple[str, str]:
        dur = self.meta.get("duration_str", "00:00")
        s = self.object_summary()
        if s.empty:
            return (f"WTHPD? analyzed {dur} of video but no stable objects were tracked.",
                    f"حلل WTHPD? فيديو مدته {dur} لكن لم يتم تتبع أي عناصر بشكل مستقر.")
        classes = s["class_name"].value_counts()
        inv_en = ", ".join(f"{n}× {c}" if n > 1 else c for c, n in classes.items())
        inv_ar = "، ".join(f"{CLASS_AR.get(c, c)}" + (f" ×{n}" if n > 1 else "") for c, n in classes.items())
        en = [f"WTHPD? analyzed {dur} of video and tracked {len(s)} objects ({inv_en})."]
        ar = [f"حلّل WTHPD? فيديو مدته {dur} وتتبّع {len(s)} عناصر ({inv_ar})."]
        ev = self.events
        if not ev.empty:
            persons = ev[(ev["event_type"] == "DETECTED") & (ev["primary_class"] == "person")]
            for _, r in persons.head(2).iterrows():
                en.append(f"{r.primary_object} appeared at {r.timestamp_str} ({r.zone}).")
                ar.append(f"ظهر {obj_ar(r.primary_object)} عند {r.timestamp_str} ({zone_ar(r.zone)}).")
            key = ev[ev["event_type"].isin(KEY_EVENT_TYPES)]
            key = key[~((key["event_type"] == "MOVED") & (~key["primary_class"].isin(PORTABLE_OBJECTS)))]
            if len(key) > 7:
                key = key.sort_values(["confidence"], ascending=False).head(7).sort_values("timestamp_sec")
            if not key.empty:
                en.append("Key moments: " + "; ".join(f"{r.timestamp_str} — {r.description_en}" for _, r in key.iterrows()) + ".")
                ar.append("أهم اللحظات: " + "؛ ".join(f"{r.timestamp_str} — {r.description_ar}" for _, r in key.iterrows()) + ".")
            n_un = int((ev["event_type"] == "UNUSUAL_EVENT").sum())
            model = "Isolation Forest" if self.anomaly_model == "isolation_forest" else "One-Class SVM"
            if n_un:
                en.append(f"The {model} anomaly model flagged {n_un} unusual episode(s).")
                ar.append(f"رصد نموذج {model} عدد {n_un} حدث/أحداث غير معتادة.")
            else:
                en.append(f"The {model} anomaly model found no unusual episodes.")
                ar.append(f"لم يرصد نموذج {model} أي أحداث غير معتادة.")
        changed = s[s["status"].isin(["contained", "taken", "disappeared", "exited"])]
        stayed = s[(s["status"] == "visible") & (s["class_name"] != "desk")]
        if not changed.empty:
            en.append("Final state: " + "; ".join(f"{r.object_label} → {r.last_known_location}" for _, r in changed.iterrows())
                      + (f"; still in view: {', '.join(stayed['object_label'])}" if not stayed.empty else "") + ".")
            ar.append("الحالة النهائية: " + "؛ ".join(f"{obj_ar(r.object_label)} ← {loc_ar(r.last_known_location)}" for _, r in changed.iterrows())
                      + (f"؛ ما زال ظاهرًا: {'، '.join(obj_ar(x) for x in stayed['object_label'])}" if not stayed.empty else "") + ".")
        return " ".join(en), " ".join(ar)

    def to_context(self) -> Dict:
        """Compact dict for LLM prompt injection."""
        s = self.object_summary()
        return {
            "video": {k: self.meta.get(k) for k in ("duration_str", "fps", "effective_fps", "width", "height")},
            "objects": s.drop(columns=["last_known_location_ar"], errors="ignore").to_dict("records"),
            "kpis": self.kpis(),
        }
