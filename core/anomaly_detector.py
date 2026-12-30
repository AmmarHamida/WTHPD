"""
Stage 5 — Unsupervised ML anomaly detection.

The video is sliced into sliding temporal windows (3.0 s, step 1.5 s). Each window is
described by a 9-dimensional behavioural feature vector, standardized, and scored by
**Isolation Forest** or **One-Class SVM**. The model score is blended with a
rule-boosted z-score deviation (essential for short clips with < 5 windows), mapped
to an intuitive 0–100 % anomaly score, and explained through its top feature spikes.
Flagged episodes are linked back to their overlapping events and injected as bilingual
`UNUSUAL_EVENT` alerts.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from config.settings import ANOMALY_FEATURES, CLASS_AR, FEATURE_LABELS, PORTABLE_OBJECTS, AnomalyConfig
from core.event_engine import EVENT_PRIORITY, ar_li, finalize_events, label_class, obj_ar
from core.video_processor import fmt_ts
from core.zones import zone_ar

log = logging.getLogger("wthpd.anomaly")

MODEL_NAMES = {"isolation_forest": "Isolation Forest", "one_class_svm": "One-Class SVM"}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class AnomalyDetector:
    def __init__(self, cfg: Optional[AnomalyConfig] = None, model: str = "isolation_forest"):
        self.cfg = cfg or AnomalyConfig()
        self.model = model if model in MODEL_NAMES else "isolation_forest"
        self.info: Dict = {}

    # ------------------------------------------------------------------ features
    def build_features(self, tracks_df: pd.DataFrame, events_df: pd.DataFrame, duration: float,
                       stable_labels: Optional[List[str]] = None) -> pd.DataFrame:
        W, S = self.cfg.window_sec, self.cfg.step_sec
        duration = float(max(duration, W))
        starts = np.arange(0.0, max(duration - W, 0.0) + 1e-6, S)
        if starts.size == 0:
            starts = np.array([0.0])
        t = tracks_df
        if t is not None and not t.empty:
            if stable_labels is not None:
                t = t[t["object_label"].isin(stable_labels)]
            t = t[t["class_name"] != "desk"]
        ev = events_df if events_df is not None else pd.DataFrame(columns=["event_type", "timestamp_sec", "end_timestamp_sec"])
        ev = ev[ev["event_type"] != "UNUSUAL_EVENT"] if not ev.empty else ev
        rows: List[Dict] = []
        for i, t0 in enumerate(starts):
            t1 = t0 + W
            f = {k: 0.0 for k in ANOMALY_FEATURES}
            top_obj, top_disp = "", 0.0
            if t is not None and not t.empty:
                w = t[(t["timestamp_sec"] >= t0) & (t["timestamp_sec"] < t1)]
                if not w.empty:
                    f["mean_velocity"] = float(w["velocity_norm"].mean())
                    f["max_velocity"] = float(w["velocity_norm"].max())
                    f["active_objects"] = float(w["object_label"].nunique())
                    for lb, sub in w[w["class_name"].isin(PORTABLE_OBJECTS)].groupby("object_label"):
                        if len(sub) >= 2:
                            d = float(np.hypot(sub["cx_norm"].iloc[-1] - sub["cx_norm"].iloc[0],
                                               sub["cy_norm"].iloc[-1] - sub["cy_norm"].iloc[0]))
                            f["portable_obj_displacement"] += d
                            if d > top_disp:
                                top_obj, top_disp = lb, d
            if not ev.empty:
                inside = ev[(ev["timestamp_sec"] >= t0) & (ev["timestamp_sec"] < t1)]
                overlap = ev[(ev["timestamp_sec"] < t1) & (ev["end_timestamp_sec"] >= t0)]
                f["event_count"] = float((inside["event_type"] != "DETECTED").sum())
                f["interaction_count"] = float((overlap["event_type"] == "INTERACTION").sum())
                f["containment_count"] = float(inside["event_type"].isin(["CONTAINED", "TAKEN_BY_PERSON"]).sum())
                f["disappearance_count"] = float(inside["event_type"].isin(["DISAPPEARED", "PERSON_EXITED"]).sum())
                f["zone_leave_count"] = float((inside["event_type"] == "ZONE_CHANGED").sum())
            rows.append({"window_id": f"W{i + 1:03d}", "t_start": round(float(t0), 2), "t_end": round(float(t1), 2),
                         "t_start_str": fmt_ts(t0), "t_end_str": fmt_ts(t1), **f,
                         "top_moving_object": top_obj})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ scoring
    def _model_decision(self, Xs: np.ndarray) -> Optional[np.ndarray]:
        n = Xs.shape[0]
        if n < 2 or np.allclose(Xs, 0):
            return None
        try:
            if self.model == "one_class_svm":
                m = OneClassSVM(nu=min(max(self.cfg.nu, 1.0 / n), 0.5), kernel="rbf", gamma="scale")
            else:
                cont = self.cfg.contamination if n >= 10 else "auto"
                m = IsolationForest(n_estimators=200, contamination=cont, random_state=42)
            m.fit(Xs)
            return m.decision_function(Xs)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("anomaly model failed (%s); using statistical fallback", exc)
            return None

    def score(self, feats: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        df = feats.copy()
        X = df[ANOMALY_FEATURES].to_numpy(dtype=float)
        n = X.shape[0]
        Xs = StandardScaler().fit_transform(X) if n >= 2 else np.zeros_like(X)
        for j, k in enumerate(ANOMALY_FEATURES):
            df[f"z_{k}"] = np.round(Xs[:, j], 3)
        zpos = np.clip(Xs, 0, None)
        max_z = zpos.max(axis=1) if n else np.array([])
        rule = 100 * _sigmoid((max_z - 2.0) * 1.3)
        rule += 18 * (df["containment_count"].to_numpy() > 0) + 8 * (df["disappearance_count"].to_numpy() > 0)
        # Explicit boost for sudden relocation of portable objects (the signature anomaly).
        j_disp = ANOMALY_FEATURES.index("portable_obj_displacement")
        rule += 10 * (Xs[:, j_disp] > 2.0) if n >= 2 else 0
        rule = np.clip(rule, 0, 100)
        d = self._model_decision(Xs)
        if d is not None:
            spread = float(np.std(d)) or 1.0
            model_score = 100 * _sigmoid(-2.0 * (d - 0.0) / spread)
            w_model = 0.55 if n >= 5 else 0.5
            final = w_model * model_score + (1 - w_model) * rule
            mode = "model+rules" if n >= 5 else "short-clip: model+z-score"
        else:
            model_score = np.full(n, np.nan)
            final = rule
            mode = "statistical z-score (rules)"
        df["model_score"] = np.round(model_score, 2)
        df["rule_score"] = np.round(rule, 2)
        df["anomaly_score"] = np.round(np.clip(final, 0, 100), 1)
        df["max_spike_z"] = np.round(max_z, 2)
        df["is_anomaly"] = (df["anomaly_score"] >= cfg.threshold) & (df["max_spike_z"] >= cfg.min_spike_z)
        tops, ren, rar = [], [], []
        for i in range(n):
            order = np.argsort(-Xs[i])
            top = [ANOMALY_FEATURES[j] for j in order[:3] if Xs[i, j] > 0.5]
            tops.append(", ".join(f"{k} (z={Xs[i, ANOMALY_FEATURES.index(k)]:+.1f})" for k in top))
            en, ar = self._reason(top[0] if top else "", df.iloc[i]["top_moving_object"])
            ren.append(en)
            rar.append(ar)
        df["top_features"] = tops
        df["reason_en"] = ren
        df["reason_ar"] = rar
        self.info = {"model": MODEL_NAMES[self.model], "n_windows": int(n), "mode": mode,
                     "threshold": cfg.threshold, "n_flagged": int(df["is_anomaly"].sum())}
        return df

    @staticmethod
    def _reason(feature: str, obj: str, anchor: Optional[Dict] = None) -> Tuple[str, str]:
        anchor = anchor or {}
        a_type = anchor.get("event_type", "")
        if feature not in ("portable_obj_displacement", "max_velocity") or not obj:
            obj = anchor.get("primary_object") or obj or ""
        cls = label_class(obj) or "object"
        cls_ar = CLASS_AR.get(cls, cls)
        target = anchor.get("secondary_object", "")
        if feature == "containment_count" or a_type in ("CONTAINED", "TAKEN_BY_PERSON"):
            obj = anchor.get("primary_object") or obj
            cls = label_class(obj) or "object"
            cls_ar = CLASS_AR.get(cls, cls)
            if a_type == "TAKEN_BY_PERSON":
                return (f"{cls.capitalize()} ({obj}) was removed from the desk and carried away by {target}",
                        f"تم أخذ {cls_ar} ({obj}) من على المكتب وحمله بواسطة {obj_ar(target)}")
            tgt = target or "a container"
            return (f"{cls.capitalize()} ({obj}) vanished into {tgt} — possible concealment",
                    f"اختفى {cls_ar} ({obj}) داخل {obj_ar(target) if target else 'حاوية'} — احتمال إخفاء")
        if feature == "zone_leave_count" and cls == "person" and str(anchor.get("location_summary", "")).startswith("Entrance/Edge"):
            return ("A person entered the scene from the edge — new actor in an empty room",
                    "دخل شخص إلى المشهد من الحافة — ظهور شخص جديد في غرفة كانت فارغة")
        table = {
            "portable_obj_displacement": (f"Sudden {cls} displacement outside normal desk baseline",
                                          f"تحرك مفاجئ {ar_li(cls_ar)} خارج النمط المعتاد للمكتب"),
            "max_velocity": (f"Unusually fast motion ({cls})", f"حركة سريعة بشكل غير معتاد ({cls_ar})"),
            "mean_velocity": ("Sustained burst of motion in the scene", "نشاط حركي مرتفع ومستمر في المشهد"),
            "disappearance_count": (f"{cls.capitalize()} left the field of view unexpectedly",
                                    f"خروج {cls_ar} من مجال الرؤية بشكل غير متوقع"),
            "zone_leave_count": (f"{cls.capitalize()} left its usual zone", f"{cls_ar} غادر منطقته المعتادة"),
            "interaction_count": ("Burst of person-object interactions", "تفاعلات متلاحقة بين الشخص والعناصر"),
            "event_count": ("Dense burst of activity compared with the rest of the video",
                            "كثافة أحداث أعلى بكثير من باقي الفيديو"),
            "active_objects": ("Unusual number of active objects", "عدد غير معتاد من العناصر النشطة"),
        }
        return table.get(feature, ("Behaviour deviates from the learned baseline", "سلوك مختلف عن النمط المعتاد"))

    # ------------------------------------------------------------------ linking
    def run(self, tracks_df: pd.DataFrame, events_df: pd.DataFrame, duration: float,
            stable_labels: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        """Returns (events_df with anomalies linked + UNUSUAL_EVENT rows, windows_df, info)."""
        feats = self.build_features(tracks_df, events_df, duration, stable_labels)
        win = self.score(feats)
        ev = events_df.copy() if events_df is not None else pd.DataFrame()
        if ev.empty:
            return finalize_events(ev), win, self.info
        ev = ev[ev["event_type"] != "UNUSUAL_EVENT"].copy()
        # Per-event anomaly score = max score of windows containing it.
        ws, we, sc = win["t_start"].to_numpy(), win["t_end"].to_numpy(), win["anomaly_score"].to_numpy()
        ev["anomaly_score"] = [float(sc[(ws <= t) & (we > t)].max()) if np.any((ws <= t) & (we > t)) else 0.0
                               for t in ev["timestamp_sec"]]
        ev["is_anomaly"] = False
        ev["anomaly_reason_en"], ev["anomaly_reason_ar"] = "", ""

        flagged = win[win["is_anomaly"]].sort_values("t_start")
        segments: List[List[int]] = []
        for idx, r in flagged.iterrows():
            if segments and r["t_start"] < win.loc[segments[-1][-1], "t_end"] - 1e-6:
                segments[-1].append(idx)
            else:
                segments.append([idx])
        new_rows: List[Dict] = []
        for seg in segments:
            seg_df = win.loc[seg]
            t0, t1 = float(seg_df["t_start"].min()), float(seg_df["t_end"].max())
            peak = seg_df.loc[seg_df["anomaly_score"].idxmax()]
            inside = ev[(ev["timestamp_sec"] >= t0) & (ev["timestamp_sec"] < t1) & (ev["event_type"] != "DETECTED")]
            anchor = None
            if not inside.empty:
                pri = inside["event_type"].map(EVENT_PRIORITY).fillna(9)
                anchor = inside.loc[pri.sort_values(kind="stable").index[0]].to_dict()
            top_feat = (peak["top_features"].split(" (")[0] if peak["top_features"] else "")
            if top_feat == "zone_leave_count" and float(peak.get("z_portable_obj_displacement", 0)) > 1.5 \
                    and label_class(peak["top_moving_object"]) in PORTABLE_OBJECTS:
                top_feat = "portable_obj_displacement"  # a portable object leaving the desk = sudden displacement
            en, ar = self._reason(top_feat, peak["top_moving_object"], anchor)
            score = float(peak["anomaly_score"])
            reason_en = f"⚠️ Unusual Event: {en}"
            reason_ar = f"⚠️ حدث غير معتاد: {ar}"
            ev.loc[inside.index, "is_anomaly"] = True
            ev.loc[inside.index, "anomaly_reason_en"] = reason_en
            ev.loc[inside.index, "anomaly_reason_ar"] = reason_ar
            ts = float(anchor["timestamp_sec"]) if anchor else float(peak["t_start"] + self.cfg.window_sec / 2)
            primary = (anchor or {}).get("primary_object") or peak["top_moving_object"] or ""
            zone = (anchor or {}).get("zone", "Unknown")
            new_rows.append({
                "event_id": "", "timestamp_sec": round(ts, 2), "timestamp_str": fmt_ts(ts),
                "end_timestamp_sec": round(t1, 2), "event_type": "UNUSUAL_EVENT",
                "primary_object": primary, "primary_class": label_class(primary),
                "secondary_object": (anchor or {}).get("secondary_object", ""), "zone": zone,
                "location_summary": (anchor or {}).get("location_summary", zone),
                "confidence": round(score / 100.0, 3),
                "description_en": f"{reason_en} ({fmt_ts(t0)}–{fmt_ts(t1)}, anomaly score {score:.0f}%, "
                                  f"{MODEL_NAMES[self.model]}; spikes: {peak['top_features'] or 'n/a'})",
                "description_ar": f"{reason_ar} ({fmt_ts(t0)}–{fmt_ts(t1)}، درجة الشذوذ {score:.0f}%، "
                                  f"نموذج {MODEL_NAMES[self.model]}؛ المنطقة: {zone_ar(zone)})",
                "keyframe_path": (anchor or {}).get("keyframe_path", ""),
                "is_anomaly": True, "anomaly_score": round(score, 1),
                "anomaly_reason_en": reason_en, "anomaly_reason_ar": reason_ar,
            })
        if new_rows:
            ev = pd.concat([ev, pd.DataFrame(new_rows)], ignore_index=True)
        self.info["n_unusual_events"] = len(new_rows)
        return finalize_events(ev), win, self.info
