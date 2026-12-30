"""
Stage 6b — "Ask WTHPD?" hybrid agentic RAG engine.

Pipeline for every question (Arabic or English):
    1. Language detection ([\\u0600-\\u06FF]) + bilingual intent / target-object parsing.
    2. Retrieval: Top-K (k=8) events from Visual Memory + object summary + anomalies.
    3. Deterministic **Structured Fact Extractor** computes exact answers
       (last seen location/time, most-moved object, anomalies, before/after exit …).
    4. If an LLM is reachable (Gemini REST → Ollama REST, or the one selected), it
       receives the facts + timeline + retrieved events (+ the evidence keyframe as
       inline base64 for Gemini) and must return strict JSON in the user's language.
    5. Any LLM failure / invalid output falls back to the deterministic answer, so
       a question NEVER crashes or comes back empty. `best_event_id` is always
       resolved to an existing evidence keyframe.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import requests

from config.settings import (
    CLASS_AR,
    CONTAINERS,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    GEMINI_ENDPOINT,
    GEMINI_MODEL,
    PORTABLE_OBJECTS,
    PREFERRED_OLLAMA_MODELS,
)
from core.event_engine import EVENT_PRIORITY, ar_li, label_class, loc_ar, obj_ar
from core.video_processor import fmt_ts, parse_ts
from core.visual_memory import extract_concepts, has_arabic, normalize_text
from core.zones import zone_ar

log = logging.getLogger("wthpd.query")

OBJECT_CONCEPTS = ["laptop", "phone", "backpack", "handbag", "suitcase", "book", "bottle", "cup", "mouse",
                   "keyboard", "person", "desk", "chair"]
SIGNIFICANT = ("INTERACTION", "MOVED", "ZONE_CHANGED", "CONTAINED", "TAKEN_BY_PERSON", "DISAPPEARED",
               "PERSON_EXITED", "UNUSUAL_EVENT")
TERMINAL = ("CONTAINED", "TAKEN_BY_PERSON", "DISAPPEARED", "PERSON_EXITED")


def detect_language(text: str) -> str:
    return "ar" if has_arabic(text) else "en"


def _cls_en(label: str) -> str:
    return label_class(label) or "object"


def _cls_ar(label: str) -> str:
    c = label_class(label)
    return CLASS_AR.get(c, c)


@dataclass
class Draft:
    answer: str
    timestamp: str = ""
    location: str = ""
    confidence: float = 70.0
    best_event_id: str = ""
    reasoning: List[str] = field(default_factory=list)


@dataclass
class QueryResult:
    question: str
    language: str
    answer: str
    timestamp: str
    location: str
    confidence: int
    best_event_id: str
    keyframe_path: str
    engine: str
    intent: str
    targets: List[str]
    reasoning: List[str]
    retrieved: List[Dict]
    latency_ms: float
    fallback_note: str = ""

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["retrieved"] = [{k: r.get(k) for k in ("event_id", "timestamp_str", "event_type", "primary_object", "score")}
                          for r in self.retrieved]
        return d


# --------------------------------------------------------------------------------------
# LLM clients (plain REST via `requests` — no heavy SDKs)
# --------------------------------------------------------------------------------------
def _parse_json(text: str) -> Optional[Dict]:
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


class GeminiClient:
    def __init__(self, api_key: str, model: str = GEMINI_MODEL, timeout: float = 45.0):
        self.api_key = (api_key or "").strip()
        self.model = model
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def generate(self, system: str, user: str, image_path: Optional[str] = None) -> Dict:
        parts: List[Dict] = [{"text": user}]
        if image_path and Path(image_path).exists():
            img = cv2.imread(image_path)
            if img is not None:
                h, w = img.shape[:2]
                if w > 960:
                    img = cv2.resize(img, (960, int(h * 960 / w)))
                ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    parts.append({"inline_data": {"mime_type": "image/jpeg",
                                                  "data": base64.b64encode(buf.tobytes()).decode()}})
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2048,
                                 "responseMimeType": "application/json",
                                 "thinkingConfig": {"thinkingBudget": 0}},
        }
        r = requests.post(GEMINI_ENDPOINT.format(model=self.model), json=body, timeout=self.timeout,
                          headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})
        if r.status_code != 200:
            raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        cands = data.get("candidates") or []
        if not cands:
            raise RuntimeError(f"Gemini returned no candidates: {str(data)[:200]}")
        text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))
        parsed = _parse_json(text)
        if not parsed:
            raise RuntimeError("Gemini output was not valid JSON")
        return parsed


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, model: str = DEFAULT_OLLAMA_MODEL, timeout: float = 120.0):
        self.base_url = (base_url or DEFAULT_OLLAMA_URL).rstrip("/")
        self.model = model or DEFAULT_OLLAMA_MODEL
        self.timeout = timeout

    def list_models(self, timeout: float = 1.5) -> List[str]:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=timeout)
            if r.status_code != 200:
                return []
            return [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
        except Exception:
            return []

    def resolve_model(self, available: List[str]) -> Optional[str]:
        if not available:
            return None
        for cand in [self.model] + PREFERRED_OLLAMA_MODELS:
            for name in available:
                if name == cand or name.split(":")[0] == cand.split(":")[0]:
                    return name
        return available[0]

    def generate(self, system: str, user: str, model: Optional[str] = None) -> Dict:
        body = {
            "model": model or self.model, "stream": False, "format": "json",
            "options": {"temperature": 0.2, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        r = requests.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:200]}")
        parsed = _parse_json(r.json().get("message", {}).get("content", ""))
        if not parsed:
            raise RuntimeError("Ollama output was not valid JSON")
        return parsed


# --------------------------------------------------------------------------------------
# Structured fact extractor (deterministic, bilingual)
# --------------------------------------------------------------------------------------
class StructuredFactExtractor:
    def __init__(self, events_df: pd.DataFrame, summary_df: pd.DataFrame, object_states: Dict[str, Dict],
                 windows_df: Optional[pd.DataFrame], meta: Dict, narrative: Tuple[str, str] = ("", ""),
                 anomaly_info: Optional[Dict] = None):
        self.ev = events_df if events_df is not None else pd.DataFrame()
        self.summary = summary_df if summary_df is not None else pd.DataFrame()
        self.states = object_states or {}
        self.windows = windows_df
        self.meta = meta or {}
        self.narrative = narrative
        self.anomaly_info = anomaly_info or {}

    # ------------------------------------------------------------------ helpers
    def event(self, eid: str) -> Optional[Dict]:
        if self.ev.empty or not eid:
            return None
        m = self.ev[self.ev["event_id"] == eid]
        return m.iloc[0].to_dict() if not m.empty else None

    def events_of(self, label: str, types: Optional[Tuple[str, ...]] = None, as_secondary: bool = False) -> pd.DataFrame:
        if self.ev.empty:
            return self.ev
        m = self.ev["primary_object"] == label
        if as_secondary:
            m |= self.ev["secondary_object"] == label
        e = self.ev[m]
        if types:
            e = e[e["event_type"].isin(types)]
        return e.sort_values("timestamp_sec")

    def best_of(self, df: pd.DataFrame) -> Optional[Dict]:
        if df is None or df.empty:
            return None
        pri = df["event_type"].map(EVENT_PRIORITY).fillna(9)
        return df.assign(_p=pri).sort_values(["_p", "timestamp_sec"]).iloc[0].drop("_p").to_dict()

    def resolve_targets(self, question: str, concepts: List[str]) -> List[str]:
        labels: List[str] = []
        for m in re.finditer(r"([a-z]+)\s*#\s*(\d+)", question.lower()):
            lb = f"{m.group(1)}#{m.group(2)}"
            if lb in self.states:
                labels.append(lb)
        self.missing = []
        if labels:
            return labels
        for c in concepts:
            if c not in OBJECT_CONCEPTS:
                continue
            cands = [lb for lb, s in self.states.items() if s["class_name"] == c]
            if not cands and c in CONTAINERS:
                cands = [lb for lb, s in self.states.items() if s["class_name"] in CONTAINERS]
            if not cands:
                if c != "person":
                    self.missing.append(c)
                continue
            if len(cands) > 1:
                def weight(lb: str) -> Tuple[int, int]:
                    n = len(self.events_of(lb, SIGNIFICANT, as_secondary=True))
                    return (int(self.states[lb]["status"] != "visible"), n)
                cands = sorted(cands, key=weight, reverse=True)
            labels.extend(cands[:1])
        return labels

    def facts(self) -> Dict:
        objs = []
        for lb, s in self.states.items():
            if s["class_name"] == "desk":
                continue
            objs.append({k: s[k] for k in ("object_label", "class_name", "status", "first_seen_str", "last_seen_str",
                                           "last_zone", "last_location", "related_object")})
        most = self._most_moved()
        anomalies = []
        if not self.ev.empty:
            for _, r in self.ev[self.ev["event_type"] == "UNUSUAL_EVENT"].iterrows():
                anomalies.append({"event_id": r.event_id, "timestamp": r.timestamp_str, "object": r.primary_object,
                                  "score": float(r.anomaly_score), "reason_en": r.anomaly_reason_en})
        exits = []
        if not self.ev.empty:
            for _, r in self.ev[self.ev["event_type"] == "PERSON_EXITED"].iterrows():
                exits.append({"event_id": r.event_id, "person": r.primary_object, "timestamp": r.timestamp_str,
                              "location": r.location_summary})
        return {"video_duration": self.meta.get("duration_str"), "objects": objs,
                "most_moved_object": most[0] if most else None,
                "most_moved_distance_norm": round(most[1], 3) if most else None,
                "anomalies": anomalies, "person_exits": exits,
                "anomaly_model": self.anomaly_info.get("model")}

    def _most_moved(self, include_person: bool = False) -> Optional[Tuple[str, float]]:
        s = self.summary
        if s is None or s.empty:
            return None
        s = s[s["class_name"] != "desk"]
        if not include_person:
            s = s[s["class_name"] != "person"]
        if s.empty:
            return None
        r = s.sort_values("total_distance_norm", ascending=False).iloc[0]
        return str(r.object_label), float(r.total_distance_norm)

    # ------------------------------------------------------------------ intent
    @staticmethod
    def detect_intent(question: str, concepts: List[str], targets: List[str]) -> str:
        qn = normalize_text(question)
        toks = set(qn.split())
        c = set(concepts)
        after = bool(toks & {"after", "afterwards", "بعد", "بعدما", "وبعد", "بعدين"})
        happened = bool(re.search(r"happen|حصل|جري|صار|حدث", qn))
        if after and ("exited" in c or "person" in c):
            return "after_person_left"
        if "unusual" in c or re.search(r"anomal|شاذ|غير طبيعي", qn):
            return "unusual"
        if "most" in c and ("moved" in c or "active" in qn or "نشاط" in qn):
            return "most_moved"
        if "changed" in c:
            return "what_changed"
        if "moved" in c and ("time" in c or targets):
            return "when_moved"
        if "contained" in c and (not targets or label_class(targets[0]) in CONTAINERS):
            return "contents"
        if "lastseen" in c or "disappeared" in c:
            return "last_seen"
        if "taken" in c and targets:
            return "fate"
        if "interaction" in c:
            return "interactions"
        if "detected" in c and ("time" in c or targets):
            return "first_seen"
        if re.search(r"how many|count|number of|كام|عدد", qn):
            return "count"
        if re.search(r"which objects|what objects|list|العناصر|الحاجات", qn):
            return "list_objects"
        if happened and targets:
            return "fate"
        if "exited" in c:
            return "after_person_left"
        if happened or re.search(r"summary|summari|overview|ملخص|لخص", qn):
            return "summary"
        if targets:
            return "fate"
        return "retrieval"

    # ------------------------------------------------------------------ answers
    def answer(self, intent: str, targets: List[str], lang: str, retrieved: List[Dict],
               question: str = "") -> Draft:
        if getattr(self, "missing", None) and not targets and intent in (
                "last_seen", "fate", "when_moved", "first_seen", "interactions", "contents"):
            return self._a_not_detected(self.missing, lang)
        fn = getattr(self, f"_a_{intent}", None)
        try:
            d = fn(targets, lang, retrieved, question) if fn else None
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("fact extractor failed for %s: %s", intent, exc)
            d = None
        if d is None or not d.answer:
            d = self._a_retrieval(targets, lang, retrieved, question)
        if d.best_event_id and not d.timestamp:
            e = self.event(d.best_event_id)
            if e:
                d.timestamp = e["timestamp_str"]
        return d

    def _a_not_detected(self, missing: List[str], lang: str) -> Draft:
        objs = [lb for lb, s in self.states.items() if s["class_name"] != "desk"]
        c = missing[0]
        en = (f"No {c} was detected in this video, so I can't tell where it was. "
              f"Tracked objects: {', '.join(objs) if objs else 'none'}.")
        ar = (f"مفيش {CLASS_AR.get(c, c)} ({c}) اترصد في الفيديو ده، فمش هقدر أحدد مكانه. "
              f"العناصر اللي اتتبعت: {'، '.join(obj_ar(o) for o in objs) if objs else 'لا يوجد'}.")
        return Draft(self._ar(lang, en, ar), "", "Not detected", 90, "", [f"Requested class '{c}' has no stable track"])

    def _ar(self, lang: str, en: str, ar: str) -> str:
        return ar if lang == "ar" else en

    def _a_last_seen(self, targets, lang, retrieved, q) -> Optional[Draft]:
        if not targets:
            rows = [s for s in self.states.values() if s["class_name"] not in ("desk",)]
            if not rows:
                return None
            lines_en = [f"• {s['object_label']}: {s['last_location']} (last seen {s['last_seen_str']})" for s in rows]
            lines_ar = [f"• {obj_ar(s['object_label'])}: {loc_ar(s['last_location'])} (آخر ظهور {s['last_seen_str']})" for s in rows]
            best = self.best_of(self.ev[self.ev["event_type"].isin(TERMINAL)]) if not self.ev.empty else None
            return Draft(self._ar(lang, "Last known location of every tracked object:\n" + "\n".join(lines_en),
                                  "آخر مكان معروف لكل عنصر تم تتبعه:\n" + "\n".join(lines_ar)),
                         best["timestamp_str"] if best else "", best["location_summary"] if best else "",
                         85, best["event_id"] if best else "", ["Listed last-known state of all objects"])
        lb = targets[0]
        s = self.states[lb]
        term = self.events_of(lb, TERMINAL)
        tev = term.iloc[-1].to_dict() if not term.empty else None
        last_any = self.events_of(lb)
        last_ev = last_any.iloc[-1].to_dict() if not last_any.empty else None
        zone, ts = s["last_zone"], s["last_seen_str"]
        c_en, c_ar = _cls_en(lb), obj_ar(lb)
        st = s["status"]
        if st == "contained" and tev:
            cont = tev["secondary_object"]
            en = (f"The {c_en} ({lb}) was last seen at {ts} in {zone}, right next to {cont}. It was then placed inside the "
                  f"{_cls_en(cont)} ({cont}) — so its last known location is: Inside {cont}.")
            ar = (f"آخر مرة اتشاف فيها {c_ar} كانت عند {ts} في {zone_ar(zone)} بجوار {obj_ar(cont)}، وبعدها تم وضعه "
                  f"داخل {_cls_ar(cont)}. آخر مكان معروف له: داخل {_cls_ar(cont)} (Inside {cont}).")
        elif st == "taken" and tev:
            p = tev["secondary_object"]
            en = (f"The {c_en} ({lb}) was last seen at {ts} in {zone}. {p} then picked it up and carried it away "
                  f"(pocketed) — last known location: with {p}.")
            ar = (f"آخر مرة اتشاف فيها {c_ar} كانت عند {ts} في {zone_ar(zone)}، وبعدها أخده {obj_ar(p)} معاه "
                  f"(في الجيب أو في إيده). آخر مكان معروف: مع {obj_ar(p)}.")
        elif st == "exited":
            en = f"{lb} was last seen at {ts} leaving the scene through {zone}."
            ar = f"آخر مرة اتشاف فيها {c_ar} كانت عند {ts} وهو بيغادر المشهد من {zone_ar(zone)}."
        elif st == "disappeared":
            en = f"The {c_en} ({lb}) was last seen at {ts} in {zone}, then disappeared from view (no container nearby)."
            ar = f"آخر مرة اتشاف فيها {c_ar} كانت عند {ts} في {zone_ar(zone)}، وبعدها اختفى عن الكاميرا (مفيش حقيبة قريبة منه)."
        else:
            en = f"The {c_en} ({lb}) is still visible at the end of the video in {zone} (last seen at {ts})."
            ar = f"{c_ar} لسه ظاهر في آخر الفيديو في {zone_ar(zone)} (آخر ظهور عند {ts})."
        best = tev or last_ev
        conf = float(best["confidence"]) * 100 if best else 75
        return Draft(self._ar(lang, en, ar), (tev or {}).get("timestamp_str", ts), s["last_location"], conf,
                     best["event_id"] if best else "",
                     [f"Target resolved → {lb}", f"Object state: status={st}, last_seen={ts}, location={s['last_location']}"])

    def _a_fate(self, targets, lang, retrieved, q) -> Optional[Draft]:
        if not targets:
            return None
        lb = targets[0]
        s = self.states[lb]
        evs = self.events_of(lb, SIGNIFICANT, as_secondary=label_class(lb) in CONTAINERS)
        flagged = evs[evs["event_type"] == "UNUSUAL_EVENT"] if not evs.empty else evs
        evs = evs[evs["event_type"] != "UNUSUAL_EVENT"] if not evs.empty else evs
        if label_class(lb) == "person":
            evs = evs[evs["event_type"] != "ZONE_CHANGED"]
        if evs.empty:
            evs = self.events_of(lb)
        if len(evs) > 7:
            pri = evs["event_type"].map(EVENT_PRIORITY).fillna(9)
            evs = evs.assign(_p=pri).sort_values(["_p", "timestamp_sec"]).head(7).drop(columns="_p").sort_values("timestamp_sec")
        lines_en = [f"• {r.timestamp_str} — {r.description_en}" for r in evs.itertuples()]
        lines_ar = [f"• {r.timestamp_str} — {r.description_ar}" for r in evs.itertuples()]
        best = self.best_of(evs)
        en = (f"Here is what happened to the {_cls_en(lb)} ({lb}):\n" + "\n".join(lines_en)
              + f"\nFinal state: {s['last_location']} (status: {s['status']}, last seen {s['last_seen_str']}).")
        ar = (f"ده اللي حصل {ar_li(obj_ar(lb))}:\n" + "\n".join(lines_ar)
              + f"\nالحالة النهائية: {loc_ar(s['last_location'])} (آخر ظهور {s['last_seen_str']}).")
        if flagged is not None and not flagged.empty:
            f0 = flagged.sort_values("anomaly_score", ascending=False).iloc[0]
            en += f"\n⚠️ Flagged as unusual at {f0.timestamp_str} ({f0.anomaly_score:.0f}%): {f0.anomaly_reason_en.replace('⚠️ Unusual Event: ', '')}."
            ar += f"\n⚠️ اتسجل كحدث غير طبيعي عند {f0.timestamp_str} ({f0.anomaly_score:.0f}%): {f0.anomaly_reason_ar.replace('⚠️ حدث غير معتاد: ', '')}."
        return Draft(self._ar(lang, en, ar), best["timestamp_str"] if best else s["last_seen_str"], s["last_location"],
                     float(best["confidence"]) * 100 if best else 70, best["event_id"] if best else "",
                     [f"Target resolved → {lb}", f"Collected {len(evs)} significant events for {lb}"])

    def _a_when_moved(self, targets, lang, retrieved, q) -> Optional[Draft]:
        if self.ev.empty:
            return None
        pool = [t for t in targets if label_class(t) != "desk"] or [lb for lb, s in self.states.items() if s["class_name"] in PORTABLE_OBJECTS]
        moves = self.ev[(self.ev["event_type"] == "MOVED") & (self.ev["primary_object"].isin(pool))].sort_values("timestamp_sec")
        if moves.empty:
            if targets:
                s = self.states[targets[0]]
                return Draft(self._ar(lang, f"No movement was detected for {targets[0]} — it stayed in {s['first_zone']} "
                                            f"(status at the end: {s['last_location']}).",
                                      f"مفيش أي حركة اترصدت {ar_li(obj_ar(targets[0]))} — فضل في {zone_ar(s['first_zone'])} "
                                      f"(الحالة في الآخر: {loc_ar(s['last_location'])})."),
                             s["last_seen_str"], s["last_location"], 80, "", ["No MOVED events for target"])
            return Draft(self._ar(lang, "No object movement was detected in this video.", "مفيش أي عنصر اتحرك في الفيديو ده."),
                         "", "", 80, "", ["No MOVED events"])
        moves = moves.assign(_dur=moves["end_timestamp_sec"] - moves["timestamp_sec"])
        best = moves.sort_values("_dur", ascending=False).iloc[0].to_dict()
        lines_en = [f"• {r.primary_object} moved {fmt_ts(r.timestamp_sec)}–{fmt_ts(r.end_timestamp_sec)} ({r.location_summary})" for r in moves.itertuples()]
        lines_ar = [f"• {obj_ar(r.primary_object)} اتحرك من {fmt_ts(r.timestamp_sec)} لحد {fmt_ts(r.end_timestamp_sec)} ({loc_ar(r.location_summary)})" for r in moves.itertuples()]
        lb = best["primary_object"]
        follow_en = follow_ar = ""
        term = self.events_of(lb, TERMINAL)
        if not term.empty:
            t = term.iloc[-1]
            follow_en = f" Afterwards: {t.description_en}."
            follow_ar = f" وبعدها: {t.description_ar}."
        head_en = (f"The {_cls_en(lb)} ({lb}) moved at {best['timestamp_str']} — from {fmt_ts(best['timestamp_sec'])} to "
                   f"{fmt_ts(best['end_timestamp_sec'])} ({best['location_summary']}).")
        head_ar = (f"{obj_ar(lb)} اتحرك عند {best['timestamp_str']} — من {fmt_ts(best['timestamp_sec'])} لحد "
                   f"{fmt_ts(best['end_timestamp_sec'])} ({loc_ar(best['location_summary'])}).")
        if len(moves) > 1:
            head_en += "\nAll movements:\n" + "\n".join(lines_en)
            head_ar += "\nكل الحركات:\n" + "\n".join(lines_ar)
        return Draft(self._ar(lang, head_en + follow_en, head_ar + follow_ar), best["timestamp_str"], best["location_summary"],
                     float(best["confidence"]) * 100, best["event_id"], [f"Found {len(moves)} MOVED event(s); longest = {best['event_id']}"])

    def _a_most_moved(self, targets, lang, retrieved, q) -> Optional[Draft]:
        include_person = "person" in [label_class(t) for t in targets]
        s = self.summary
        if s is None or s.empty:
            return None
        s = s[s["class_name"] != "desk"]
        if not include_person and (s["class_name"] != "person").any():
            s = s[s["class_name"] != "person"]
        if s.empty:
            return None
        s = s.sort_values("total_distance_norm", ascending=False)
        top = s.iloc[0]
        lb = str(top.object_label)
        moves = self.events_of(lb, ("MOVED",))
        best = self.best_of(self.events_of(lb, ("CONTAINED", "TAKEN_BY_PERSON", "MOVED", "PERSON_EXITED", "ZONE_CHANGED")))
        runner = s.iloc[1] if len(s) > 1 else None
        en = (f"The {_cls_en(lb)} ({lb}) moved the most: total path {top.total_distance_norm:.2f} (normalized frame units) "
              f"across {len(moves)} movement event(s), peak speed {top.max_velocity:.2f}/s. Final location: {top.last_known_location}.")
        ar = (f"أكتر عنصر اتحرك هو {obj_ar(lb)}: إجمالي مسافة {top.total_distance_norm:.2f} (بوحدات الكادر) "
              f"في {len(moves)} حركة، وأقصى سرعة {top.max_velocity:.2f}/ث. آخر مكان: {loc_ar(top.last_known_location)}.")
        if runner is not None:
            en += f" Runner-up: {runner.object_label} ({runner.total_distance_norm:.2f})."
            ar += f" وبعده: {obj_ar(runner.object_label)} ({runner.total_distance_norm:.2f})."
        return Draft(self._ar(lang, en, ar), best["timestamp_str"] if best else top.first_seen,
                     str(top.last_known_location), 92 if best else 80, best["event_id"] if best else "",
                     [f"Ranked {len(s)} objects by total_distance_norm", f"Top = {lb} ({top.total_distance_norm:.3f})"])

    def _a_what_changed(self, targets, lang, retrieved, q) -> Optional[Draft]:
        lines_en, lines_ar, cands = [], [], []
        for lb, s in self.states.items():
            if s["class_name"] == "desk":
                continue
            if s["status"] in ("contained", "taken", "disappeared"):
                term = self.events_of(lb, TERMINAL)
                t = term.iloc[-1] if not term.empty else None
                when = t.timestamp_str if t is not None else s["last_seen_str"]
                lines_en.append(f"• {lb}: {s['first_zone']} → {s['last_location']} ({when})")
                lines_ar.append(f"• {obj_ar(lb)}: {zone_ar(s['first_zone'])} ← {loc_ar(s['last_location'])} ({when})")
                if t is not None:
                    cands.append(t)
            elif s["class_name"] == "person":
                ex = self.events_of(lb, ("PERSON_EXITED",))
                lines_en.append(f"• {lb}: entered at {s['first_seen_str']}" + (f", exited at {ex.iloc[-1].timestamp_str}" if not ex.empty else ", still present"))
                lines_ar.append(f"• {obj_ar(lb)}: دخل عند {s['first_seen_str']}" + (f" وخرج عند {ex.iloc[-1].timestamp_str}" if not ex.empty else " ولسه موجود"))
                if not ex.empty:
                    cands.append(ex.iloc[-1])
            else:
                mv = self.events_of(lb, ("MOVED",))
                if not mv.empty:
                    lines_en.append(f"• {lb}: moved ({mv.iloc[-1].location_summary}) at {mv.iloc[-1].timestamp_str}, now in {s['last_zone']}")
                    lines_ar.append(f"• {obj_ar(lb)}: اتحرك ({loc_ar(mv.iloc[-1].location_summary)}) عند {mv.iloc[-1].timestamp_str} ودلوقتي في {zone_ar(s['last_zone'])}")
                    cands.append(mv.iloc[-1])
        unchanged = [lb for lb, s in self.states.items() if s["status"] == "visible" and s["class_name"] not in ("desk", "person")
                     and self.events_of(lb, ("MOVED",)).empty]
        if not lines_en:
            return Draft(self._ar(lang, "Nothing significant changed — all objects stayed where they were.",
                                  "مفيش حاجة مهمة اتغيرت — كل العناصر فضلت في مكانها."), "", "", 80, "", ["No state changes"])
        en = "What changed between the start and the end of the video:\n" + "\n".join(lines_en)
        ar = "اللي اتغير من أول الفيديو لآخره:\n" + "\n".join(lines_ar)
        if unchanged:
            en += f"\nUnchanged: {', '.join(unchanged)}."
            ar += f"\nفضل زي ما هو: {'، '.join(obj_ar(x) for x in unchanged)}."
        best = self.best_of(pd.DataFrame([c.to_dict() if hasattr(c, "to_dict") else c for c in cands])) if cands else None
        return Draft(self._ar(lang, en, ar), best["timestamp_str"] if best else "", best["location_summary"] if best else "",
                     90, best["event_id"] if best else "", [f"Compared first vs last state of {len(self.states)} objects"])

    def _a_after_person_left(self, targets, lang, retrieved, q) -> Optional[Draft]:
        ex = self.ev[self.ev["event_type"] == "PERSON_EXITED"].sort_values("timestamp_sec") if not self.ev.empty else pd.DataFrame()
        if ex.empty:
            persons = [lb for lb, s in self.states.items() if s["class_name"] == "person"]
            if not persons:
                return Draft(self._ar(lang, "No person was detected in this video, so there is no exit to reason about.",
                                      "مفيش أي شخص اترصد في الفيديو، فمفيش لحظة خروج نقدر نحلل بعدها."), "", "", 85, "", ["No persons"])
            p = persons[0]
            s = self.states[p]
            return Draft(self._ar(lang, f"No exit was detected — {p} was last seen at {s['last_seen_str']} in {s['last_zone']}.",
                                  f"مفيش خروج اترصد — {obj_ar(p)} آخر ظهور ليه عند {s['last_seen_str']} في {zone_ar(s['last_zone'])}."),
                         s["last_seen_str"], s["last_location"], 70, "", ["No PERSON_EXITED event"])
        e = ex.iloc[-1]
        t_exit = float(e.timestamp_sec)
        after = self.ev[(self.ev["timestamp_sec"] > t_exit + 0.05) & (~self.ev["event_type"].isin(["UNUSUAL_EVENT"]))]
        gone_en, gone_ar, stay = [], [], []
        for lb, s in self.states.items():
            if s["class_name"] in ("desk", "person"):
                continue
            if s["status"] == "visible":
                stay.append(lb)
            else:
                term = self.events_of(lb, TERMINAL)
                when = term.iloc[-1].timestamp_str if not term.empty else s["last_seen_str"]
                gone_en.append(f"{lb} is no longer in its original place — {s['last_location']} (since {when})")
                gone_ar.append(f"{obj_ar(lb)} مبقاش في مكانه — {loc_ar(s['last_location'])} (من {when})")
        en = f"{e.primary_object} left the scene at {e.timestamp_str} ({e.location_summary}). "
        ar = f"{obj_ar(e.primary_object)} مشي من المشهد عند {e.timestamp_str} ({loc_ar(e.location_summary)}). "
        if after.empty:
            en += "After that, no further activity was detected until the end of the video."
            ar += "بعد كده مفيش أي نشاط تاني اترصد لحد آخر الفيديو."
        else:
            en += "After that: " + "; ".join(f"{r.timestamp_str} {r.description_en}" for r in after.head(5).itertuples()) + "."
            ar += "بعد كده: " + "؛ ".join(f"{r.timestamp_str} {r.description_ar}" for r in after.head(5).itertuples()) + "."
        if gone_en:
            en += "\nScene after the exit: " + "; ".join(gone_en) + "."
            ar += "\nالمشهد بعد الخروج: " + "؛ ".join(gone_ar) + "."
        if stay:
            en += f"\nStill in place: {', '.join(stay)}."
            ar += f"\nلسه في مكانه: {'، '.join(obj_ar(x) for x in stay)}."
        return Draft(self._ar(lang, en, ar), e.timestamp_str, e.location_summary, float(e.confidence) * 100, e.event_id,
                     [f"Exit event {e.event_id} at {e.timestamp_str}", f"{len(after)} events after exit",
                      f"{len(gone_en)} objects changed state before the exit"])

    def _a_unusual(self, targets, lang, retrieved, q) -> Optional[Draft]:
        model = self.anomaly_info.get("model", "the anomaly model")
        un = self.ev[self.ev["event_type"] == "UNUSUAL_EVENT"].sort_values("anomaly_score", ascending=False) if not self.ev.empty else pd.DataFrame()
        if un.empty:
            peak_txt_en = peak_txt_ar = ""
            if self.windows is not None and not self.windows.empty:
                pk = self.windows.loc[self.windows["anomaly_score"].idxmax()]
                peak_txt_en = f" The highest window score was {pk.anomaly_score:.0f}% at {pk.t_start_str}, below the alert threshold."
                peak_txt_ar = f" أعلى درجة شذوذ كانت {pk.anomaly_score:.0f}% عند {pk.t_start_str}، وده أقل من حد التنبيه."
            return Draft(self._ar(lang, f"No unusual events were flagged by {model}.{peak_txt_en}",
                                  f"نموذج {model} مالقاش أي أحداث غير طبيعية.{peak_txt_ar}"), "", "", 80, "", ["No UNUSUAL_EVENT rows"])
        top = un.iloc[0]
        chrono = un.sort_values("timestamp_sec")
        lines_en = [f"• {r.timestamp_str} — {r.anomaly_reason_en.replace('⚠️ Unusual Event: ', '')} ({r.anomaly_score:.0f}%)" for r in chrono.itertuples()]
        lines_ar = [f"• {r.timestamp_str} — {r.anomaly_reason_ar.replace('⚠️ حدث غير معتاد: ', '')} ({r.anomaly_score:.0f}%)" for r in chrono.itertuples()]
        en = f"{model} flagged {len(un)} unusual event(s):\n" + "\n".join(lines_en) + f"\nMost anomalous: {top.timestamp_str} ({top.anomaly_score:.0f}%)."
        ar = f"نموذج {model} رصد {len(un)} حدث/أحداث غير طبيعية:\n" + "\n".join(lines_ar) + f"\nأغرب لحظة: {top.timestamp_str} ({top.anomaly_score:.0f}%)."
        return Draft(self._ar(lang, en, ar), top.timestamp_str, top.location_summary, float(top.anomaly_score), top.event_id,
                     [f"{len(un)} UNUSUAL_EVENT rows from {model}", f"Top anomaly {top.event_id} score={top.anomaly_score:.0f}%"])

    def _a_interactions(self, targets, lang, retrieved, q) -> Optional[Draft]:
        if self.ev.empty:
            return None
        it = self.ev[self.ev["event_type"] == "INTERACTION"]
        if targets:
            lb = targets[0]
            it = it[(it["primary_object"] == lb) | (it["secondary_object"] == lb)]
        if it.empty:
            return Draft(self._ar(lang, "No person-object interactions were detected" + (f" for {targets[0]}." if targets else "."),
                                  "مفيش أي تفاعل اترصد" + (f" مع {obj_ar(targets[0])}." if targets else ".")), "", "", 75, "", ["No INTERACTION events"])
        it = it.sort_values("timestamp_sec")
        best = it.assign(_d=it["end_timestamp_sec"] - it["timestamp_sec"]).sort_values("_d", ascending=False).iloc[0]
        en = "Interactions detected:\n" + "\n".join(f"• {r.description_en}" for r in it.itertuples())
        ar = "التفاعلات اللي اترصدت:\n" + "\n".join(f"• {r.description_ar}" for r in it.itertuples())
        return Draft(self._ar(lang, en, ar), best.timestamp_str, best.location_summary, float(best.confidence) * 100, best.event_id,
                     [f"{len(it)} INTERACTION events"])

    def _a_first_seen(self, targets, lang, retrieved, q) -> Optional[Draft]:
        if not targets:
            return None
        lb = targets[0]
        d = self.events_of(lb, ("DETECTED",))
        s = self.states[lb]
        e = d.iloc[0] if not d.empty else None
        en = f"{lb} first appeared at {s['first_seen_str']} in {s['first_zone']}."
        ar = f"{obj_ar(lb)} ظهر لأول مرة عند {s['first_seen_str']} في {zone_ar(s['first_zone'])}."
        return Draft(self._ar(lang, en, ar), s["first_seen_str"], s["first_zone"], float(e.confidence) * 100 if e is not None else 75,
                     e.event_id if e is not None else "", ["DETECTED event lookup"])

    def _a_contents(self, targets, lang, retrieved, q) -> Optional[Draft]:
        if self.ev.empty:
            return None
        c = self.ev[self.ev["event_type"] == "CONTAINED"]
        if targets and label_class(targets[0]) in CONTAINERS:
            c = c[c["secondary_object"] == targets[0]]
        if c.empty:
            return Draft(self._ar(lang, "No object was observed going into a bag or container.",
                                  "مفيش أي عنصر اتشاف وهو بيتحط في شنطة أو حاوية."), "", "", 75, "", ["No CONTAINED events"])
        en = "Objects placed inside containers:\n" + "\n".join(f"• {r.primary_object} → inside {r.secondary_object} at {r.timestamp_str}" for r in c.itertuples())
        ar = "العناصر اللي اتحطت جوه حاوية:\n" + "\n".join(f"• {obj_ar(r.primary_object)} ← داخل {obj_ar(r.secondary_object)} عند {r.timestamp_str}" for r in c.itertuples())
        b = c.iloc[0]
        return Draft(self._ar(lang, en, ar), b.timestamp_str, b.location_summary, float(b.confidence) * 100, b.event_id, ["CONTAINED events"])

    def _a_count(self, targets, lang, retrieved, q) -> Optional[Draft]:
        objs = {lb: s for lb, s in self.states.items() if s["class_name"] != "desk"}
        if targets:
            cls = label_class(targets[0])
            objs = {lb: s for lb, s in objs.items() if s["class_name"] == cls}
        counts = pd.Series([s["class_name"] for s in objs.values()]).value_counts() if objs else pd.Series(dtype=int)
        en = f"{len(objs)} tracked object(s): " + ", ".join(f"{n}× {c}" for c, n in counts.items()) + "."
        ar = f"عدد العناصر المتتبعة: {len(objs)} — " + "، ".join(f"{CLASS_AR.get(c, c)} ×{n}" for c, n in counts.items()) + "."
        return Draft(self._ar(lang, en, ar), "", "", 90, "", ["Counted stable tracked objects"])

    def _a_list_objects(self, targets, lang, retrieved, q) -> Optional[Draft]:
        rows = [s for s in self.states.values() if s["class_name"] != "desk"]
        en = "Tracked objects:\n" + "\n".join(f"• {s['object_label']} — first {s['first_seen_str']}, last {s['last_seen_str']}, {s['last_location']}" for s in rows)
        ar = "العناصر المتتبعة:\n" + "\n".join(f"• {obj_ar(s['object_label'])} — أول ظهور {s['first_seen_str']}، آخر ظهور {s['last_seen_str']}، {loc_ar(s['last_location'])}" for s in rows)
        return Draft(self._ar(lang, en, ar), "", "", 90, "", ["Listed objects"])

    def _a_summary(self, targets, lang, retrieved, q) -> Optional[Draft]:
        en, ar = self.narrative
        best = self.best_of(self.ev[~self.ev["event_type"].isin(["DETECTED", "UNUSUAL_EVENT"])]) if not self.ev.empty else None
        return Draft(self._ar(lang, en, ar), best["timestamp_str"] if best else "", best["location_summary"] if best else "",
                     88, best["event_id"] if best else "", ["Executive narrative from analytics engine"])

    def _a_retrieval(self, targets, lang, retrieved, q) -> Draft:
        if not retrieved:
            return Draft(self._ar(lang, "I couldn't find any events in this video's memory that match your question.",
                                  "مالقيتش أي أحداث في ذاكرة الفيديو ليها علاقة بسؤالك."), "", "", 30, "", ["Empty retrieval"])
        top = retrieved[0]
        others = retrieved[1:3]
        en = f"The most relevant moment I found: {top['description_en']} at {top['timestamp_str']} ({top['location_summary']})."
        ar = f"أقرب لحظة لسؤالك: {top['description_ar']} عند {top['timestamp_str']} ({loc_ar(top['location_summary'])})."
        if others:
            en += "\nRelated: " + "; ".join(f"{o['timestamp_str']} {o['description_en']}" for o in others)
            ar += "\nأحداث مرتبطة: " + "؛ ".join(f"{o['timestamp_str']} {o['description_ar']}" for o in others)
        conf = float(np.clip(40 + 120 * float(top.get("score", 0)), 35, 85))
        return Draft(self._ar(lang, en, ar), top["timestamp_str"], top["location_summary"], conf, top["event_id"],
                     [f"Semantic retrieval top-1 = {top['event_id']} (score {top.get('score', 0):.3f})"])


# --------------------------------------------------------------------------------------
# Query engine
# --------------------------------------------------------------------------------------
SYSTEM_PROMPT = """You are "WTHPD?" (What Happened?), a spatial-temporal video intelligence analyst.
You answer questions about ONE processed video using ONLY the STRUCTURED FACTS, EVENT TIMELINE and RETRIEVED EVENTS
provided (and the attached annotated evidence keyframe, if any). Never invent objects, times, locations or numbers.
Prefer the STRUCTURED FACTS and the DETERMINISTIC DRAFT for exact values — they were computed from the tracking data.
Language rule: reply in {language}. {language_hint}
Return ONLY a JSON object with exactly these keys:
{{"answer": "<clear, natural answer, 1-5 sentences>", "timestamp": "MM:SS", "location": "<zone or 'Inside backpack#3' style>",
  "confidence": <integer 0-100>, "best_event_id": "<one event_id from the timeline, e.g. E012>"}}"""

LANG_HINT = {
    "ar": "Write natural, clear Arabic (Egyptian-friendly Modern Standard Arabic is fine). Keep technical terms such as "
          "Timestamp, Confidence, Desk Zone, Backpack and object ids like laptop#2 in Latin script.",
    "en": "Write concise, natural English.",
}


class QueryEngine:
    def __init__(self, memory, events_df: pd.DataFrame, summary_df: pd.DataFrame, object_states: Dict[str, Dict],
                 windows_df: Optional[pd.DataFrame] = None, meta: Optional[Dict] = None,
                 narrative: Tuple[str, str] = ("", ""), background_path: str = "",
                 anomaly_info: Optional[Dict] = None):
        self.memory = memory
        self.events = events_df if events_df is not None else pd.DataFrame()
        self.facts = StructuredFactExtractor(events_df, summary_df, object_states, windows_df, meta or {}, narrative, anomaly_info)
        self.background_path = background_path or ""

    # ------------------------------------------------------------------ keyframes
    def resolve_keyframe(self, event_id: str, timestamp: str = "") -> str:
        ev = self.events
        if ev is None or ev.empty:
            return self.background_path if self.background_path and Path(self.background_path).exists() else ""
        e = self.facts.event(event_id)
        if e and e.get("keyframe_path") and Path(e["keyframe_path"]).exists():
            return e["keyframe_path"]
        t = parse_ts(timestamp) if timestamp else (float(e["timestamp_sec"]) if e else None)
        has = ev[ev["keyframe_path"].astype(str).map(lambda p: bool(p) and Path(p).exists())]
        if not has.empty:
            if t is None:
                t = 0.0
            i = (has["timestamp_sec"] - t).abs().idxmin()
            return str(has.loc[i, "keyframe_path"])
        return self.background_path if self.background_path and Path(self.background_path).exists() else ""

    # ------------------------------------------------------------------ prompt
    def _context(self, question: str, lang: str, draft: Draft, retrieved: List[Dict], intent: str) -> str:
        timeline = []
        if not self.events.empty:
            for r in self.events.head(160).itertuples():
                sec = f" -> {r.secondary_object}" if r.secondary_object else ""
                timeline.append(f"{r.event_id} | {r.timestamp_str} | {r.event_type} | {r.primary_object}{sec} | "
                                f"{r.location_summary} | conf={float(r.confidence):.2f} | {r.description_en}")
        ret = [f"{r['event_id']} | {r['timestamp_str']} | {r['event_type']} | {r['description_en']} | {r['description_ar']}"
               for r in retrieved]
        draft_json = {"intent": intent, "answer": draft.answer, "timestamp": draft.timestamp,
                      "location": draft.location, "best_event_id": draft.best_event_id}
        return (
            f"USER QUESTION ({'Arabic' if lang == 'ar' else 'English'}): {question}\n\n"
            f"STRUCTURED FACTS:\n{json.dumps(self.facts.facts(), ensure_ascii=False, default=str)}\n\n"
            f"DETERMINISTIC DRAFT (verified from data):\n{json.dumps(draft_json, ensure_ascii=False)}\n\n"
            f"TOP RETRIEVED EVENTS:\n" + "\n".join(ret) + "\n\n"
            f"EVENT TIMELINE:\n" + "\n".join(timeline)
        )

    def _validate(self, data: Dict, draft: Draft, lang: str) -> Tuple[Draft, str]:
        note = ""
        answer = str(data.get("answer") or "").strip()
        if not answer:
            raise ValueError("empty answer")
        if lang == "ar" and not has_arabic(answer):
            raise ValueError("LLM answered in the wrong language")
        eid = str(data.get("best_event_id") or "").strip()
        if not self.facts.event(eid):
            note = f"LLM best_event_id '{eid}' invalid → using {draft.best_event_id or 'nearest frame'}"
            eid = draft.best_event_id
        ts = str(data.get("timestamp") or "").strip()
        if not re.fullmatch(r"\d{1,3}:\d{2}", ts):
            e = self.facts.event(eid)
            ts = e["timestamp_str"] if e else draft.timestamp
        try:
            conf = float(data.get("confidence", draft.confidence))
            conf = conf * 100 if conf <= 1.0 else conf
        except (TypeError, ValueError):
            conf = draft.confidence
        loc = str(data.get("location") or draft.location or "").strip()
        return Draft(answer, ts, loc, float(np.clip(conf, 1, 99)), eid, list(draft.reasoning)), note

    # ------------------------------------------------------------------ main entry
    def ask(self, question: str, mode: str = "auto", gemini_key: Optional[str] = None,
            ollama_url: Optional[str] = None, ollama_model: Optional[str] = None,
            attach_image: bool = True) -> QueryResult:
        t0 = time.perf_counter()
        question = (question or "").strip()
        lang = detect_language(question)
        concepts = extract_concepts(question)
        targets = self.facts.resolve_targets(question, concepts)
        intent = self.facts.detect_intent(question, concepts, targets)
        retrieved = self.memory.search(question, k=8) if self.memory is not None else []
        ret_ms = getattr(self.memory, "last_latency_ms", 0.0)
        draft = self.facts.answer(intent, targets, lang, retrieved, question)
        reasoning = [
            f"Language: {'Arabic' if lang == 'ar' else 'English'} · concepts={concepts or '∅'}",
            f"Intent: {intent} · targets={targets or '∅'}",
            f"Retrieved {len(retrieved)} events via {getattr(self.memory, 'backend', 'n/a')} in {ret_ms:.1f} ms",
            *draft.reasoning,
        ]
        engine = "Smart Offline Engine (deterministic)"
        note = ""
        final = draft
        gemini_key = (gemini_key if gemini_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        ollama_url = ollama_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
        ollama_model = ollama_model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        system = SYSTEM_PROMPT.format(language="Arabic" if lang == "ar" else "English", language_hint=LANG_HINT[lang])

        order: List[str] = []
        if mode == "auto":
            order = ["gemini", "ollama"]
        elif mode in ("gemini", "ollama"):
            order = [mode]
        if question and order:
            user = self._context(question, lang, draft, retrieved, intent)
            for backend in order:
                try:
                    if backend == "gemini":
                        if not gemini_key:
                            reasoning.append("Gemini skipped: no GEMINI_API_KEY")
                            continue
                        img = self.resolve_keyframe(draft.best_event_id, draft.timestamp) if attach_image else None
                        data = GeminiClient(gemini_key).generate(system, user, img)
                        final, note = self._validate(data, draft, lang)
                        engine = f"Google {GEMINI_MODEL} (REST{' + keyframe' if img else ''})"
                    else:
                        client = OllamaClient(ollama_url, ollama_model)
                        model = client.resolve_model(client.list_models())
                        if not model:
                            reasoning.append(f"Ollama skipped: no server/models at {client.base_url}")
                            continue
                        data = client.generate(system, user, model)
                        final, note = self._validate(data, draft, lang)
                        engine = f"Local Ollama · {model}"
                    reasoning.append(f"LLM answer validated (JSON schema, language, event id) via {engine}")
                    break
                except Exception as exc:
                    reasoning.append(f"{backend} failed → {str(exc)[:140]}")
                    final = draft
            else:
                if order:
                    note = note or "LLM unavailable → answered by the deterministic offline engine"
        kf = self.resolve_keyframe(final.best_event_id, final.timestamp)
        if note:
            reasoning.append(note)
        return QueryResult(
            question=question, language=lang, answer=final.answer, timestamp=final.timestamp or "—",
            location=final.location or "—", confidence=int(round(final.confidence)),
            best_event_id=final.best_event_id or "", keyframe_path=kf, engine=engine, intent=intent,
            targets=targets, reasoning=reasoning, retrieved=retrieved,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1), fallback_note=note,
        )


def ollama_models(base_url: str) -> List[str]:
    """Helper for the sidebar model dropdown."""
    return OllamaClient(base_url).list_models()
