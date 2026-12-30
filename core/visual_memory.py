"""
Stage 6a — Visual Memory.

* **SQLite** structured store per run (`run_memory.sqlite`): events, object summary,
  anomaly windows and object states.
* **Vector store**: every event's combined bilingual text is indexed into ChromaDB
  (`chromadb.PersistentClient`) when it is installed, using an offline, CPU-instant
  char-n-gram hashing embedder (no model download, works for Arabic + English).
* **MultilingualHybridRetriever**: char_wb (3–5) TF-IDF + word TF-IDF with Arabic
  orthographic normalization and an EN/AR(Egyptian) concept lexicon. It is always
  available and is blended with Chroma's similarity when Chroma is present — so
  semantic search never breaks, even when Chroma wheels are missing on the host.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

log = logging.getLogger("wthpd.memory")

try:  # Optional dependency — never let it crash the app.
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    import chromadb  # type: ignore
    from chromadb.config import Settings as ChromaSettings  # type: ignore

    CHROMA_AVAILABLE = True
except Exception:  # pragma: no cover - depends on platform wheels
    chromadb = None  # type: ignore
    ChromaSettings = None  # type: ignore
    CHROMA_AVAILABLE = False

# --------------------------------------------------------------------------------------
# Bilingual normalization + concept lexicon (English / MSA / Egyptian Arabic)
# --------------------------------------------------------------------------------------
_AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_AR_PUNCT = re.compile(r"[؟،؛«»“”\"'`!?.,;:()\[\]{}|/\\]+")
_ARABIC = re.compile(r"[؀-ۿ]")

_PHRASE_FIX = {
    "left area": "left_area", "right area": "right_area", "center area": "center_area",
    "desk zone": "desk_zone", "entrance/edge": "entrance_edge", "center/desk area": "center_area",
}


def normalize_text(text: str) -> str:
    """Lower-case, strip Arabic diacritics/tatweel, unify alef/ya/ta-marbuta forms."""
    s = str(text or "").lower()
    for a, b in _PHRASE_FIX.items():
        s = s.replace(a, b)
    s = _AR_DIACRITICS.sub("", s)
    s = re.sub("[إأآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = _AR_PUNCT.sub(" ", s)
    s = s.replace("→", " ").replace("←", " ").replace("–", " ").replace("—", " ")
    return re.sub(r"\s+", " ", s).strip()


def has_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text or ""))


_RAW_LEXICON: Dict[str, List[str]] = {
    # objects
    "laptop": ["laptop", "notebook", "computer", "macbook", "لابتوب", "لاب توب", "اللاب", "كمبيوتر", "حاسوب", "حاسب", "الجهاز"],
    "phone": ["phone", "cellphone", "mobile", "iphone", "smartphone", "موبايل", "موبيل", "تليفون", "تلفون", "هاتف", "جوال", "فون"],
    "backpack": ["backpack", "bag", "rucksack", "schoolbag", "شنطه", "حقيبه", "باك باك"],
    "handbag": ["handbag", "purse", "شنطه يد", "حقيبه يد"],
    "suitcase": ["suitcase", "luggage", "شنطه سفر", "حقيبه سفر"],
    "book": ["book", "كتاب", "كراسه", "دفتر"],
    "bottle": ["bottle", "زجاجه", "ازازه", "قزازه", "زمزميه"],
    "cup": ["cup", "mug", "كوب", "كوبايه", "كبايه", "فنجان"],
    "mouse": ["mouse", "ماوس", "فاره"],
    "keyboard": ["keyboard", "كيبورد", "لوحه المفاتيح"],
    "person": ["person", "man", "woman", "guy", "someone", "somebody", "people", "human", "شخص", "راجل", "ست", "انسان", "حد", "بني ادم", "الشخص"],
    "desk": ["desk", "table", "مكتب", "ترابيزه", "طاوله", "طربيزه", "تربيزه"],
    "chair": ["chair", "كرسي"],
    # concepts
    "moved": ["move", "moved", "moving", "movement", "displaced", "displacement", "shifted", "relocated", "اتحرك", "تحرك", "حركه", "يتحرك", "اتنقل", "نقل", "اتشال", "اتزق"],
    "contained": ["inside", "into", "contained", "container", "hidden", "hide", "جوه", "جوا", "داخل", "حط", "اتحط", "وضع", "اخفي", "خبي", "اتخبي"],
    "taken": ["taken", "took", "picked", "carried", "carry", "pocket", "pocketed", "grabbed", "اخد", "خد", "اخذ", "شال", "مسك", "جيب", "حمل", "اخده"],
    "disappeared": ["disappeared", "disappear", "vanished", "gone", "missing", "lost", "اختفي", "ضاع", "راح", "مختفي"],
    "lastseen": ["where", "location", "last", "seen", "located", "فين", "اين", "مكان", "مكانه", "اخر", "اتشاف", "شوفته", "موجود"],
    "exited": ["exit", "exited", "leave", "leaving", "left", "walked out", "مشي", "خرج", "غادر", "طلع", "مغادره", "خروج"],
    "interaction": ["interact", "interacted", "interaction", "touched", "touch", "used", "using", "handled", "اتعامل", "لمس", "استخدم", "بيستخدم", "تفاعل", "شغال"],
    "unusual": ["unusual", "anomaly", "anomalous", "strange", "weird", "suspicious", "abnormal", "odd", "غريب", "غريبه", "طبيعي", "طبيعيه", "معتاد", "شاذ", "مريب", "شذوذ"],
    "detected": ["detected", "appeared", "appear", "entered", "first", "ظهر", "اترصد", "رصد", "دخل", "بدايه"],
    "changed": ["change", "changed", "changes", "difference", "اتغير", "تغير", "اختلف", "فرق", "تغيير"],
    "time": ["when", "time", "timestamp", "امتي", "متي", "امته", "وقت", "الساعه", "دقيقه"],
    "most": ["most", "max", "maximum", "biggest", "اكتر", "اكثر", "اكبر"],
}

_ARABIC_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال", "و", "ب", "ل", "ف")


def _build_lexicon() -> Tuple[Dict[str, Set[str]], List[Tuple[str, str]]]:
    single: Dict[str, Set[str]] = {}
    multi: List[Tuple[str, str]] = []
    for concept, variants in _RAW_LEXICON.items():
        for v in variants:
            nv = normalize_text(v)
            if " " in nv:
                multi.append((nv, concept))
            else:
                single.setdefault(nv, set()).add(concept)
    return single, multi


_SINGLE, _MULTI = _build_lexicon()


def token_variants(tok: str) -> Set[str]:
    out = {tok}
    for p in _ARABIC_PREFIXES:
        if tok.startswith(p) and len(tok) - len(p) >= 2:
            out.add(tok[len(p):])
    if tok.isascii():
        if tok.endswith("s") and len(tok) > 3:
            out.add(tok[:-1])
        return out
    # Arabic suffixes (verb person / pronoun endings): اتحركت → اتحرك, مكانه → مكان
    for base in list(out):
        for suf in ("وها", "ها", "هم", "وا", "ت", "ه", "ي"):
            if base.endswith(suf) and len(base) - len(suf) >= 3:
                out.add(base[: -len(suf)])
    return out


def extract_concepts(text: str) -> List[str]:
    """Bilingual concepts found in `text` (ordered by first appearance)."""
    norm = normalize_text(text)
    found: List[str] = []
    for phrase, concept in _MULTI:
        if phrase in norm and concept not in found:
            found.append(concept)
    for tok in norm.split():
        base = tok.split("#")[0]
        for v in token_variants(base):
            for c in sorted(_SINGLE.get(v, ())):
                if c not in found:
                    found.append(c)
    return found


def expand_text(text: str) -> str:
    """Normalized text + canonical concept tokens (bridges Arabic ↔ English)."""
    norm = normalize_text(text)
    concepts = extract_concepts(text)
    return f"{norm} {' '.join(f'{c} {c}' for c in concepts)}".strip()


def event_document(row: Dict) -> str:
    return (f"{row.get('timestamp_str', '')} | {row.get('event_type', '')} | {row.get('primary_object', '')} | "
            f"{row.get('location_summary', '')} | {row.get('description_en', '')} | {row.get('description_ar', '')}")


# --------------------------------------------------------------------------------------
# Retriever
# --------------------------------------------------------------------------------------
class MultilingualHybridRetriever:
    """Char-n-gram + word TF-IDF hybrid retriever (instant on CPU, Arabic + English)."""

    def __init__(self, char_weight: float = 0.45):
        self.char_weight = char_weight
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.word_vec = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)[\w#]+", ngram_range=(1, 2), sublinear_tf=True)
        self.ids: List[str] = []
        self._Xc = None
        self._Xw = None

    @property
    def fitted(self) -> bool:
        return self._Xc is not None

    def fit(self, docs: List[str], ids: List[str]) -> "MultilingualHybridRetriever":
        self.ids = list(ids)
        if not docs:
            self._Xc = self._Xw = None
            return self
        expanded = [expand_text(d) for d in docs]
        self._Xc = self.char_vec.fit_transform(expanded)
        self._Xw = self.word_vec.fit_transform(expanded)
        return self

    def scores(self, query: str) -> np.ndarray:
        if not self.fitted:
            return np.zeros(0)
        q = expand_text(query)
        sc = linear_kernel(self.char_vec.transform([q]), self._Xc).ravel()
        sw = linear_kernel(self.word_vec.transform([q]), self._Xw).ravel()
        return self.char_weight * sc + (1 - self.char_weight) * sw


class HashingEmbedder:
    """Stateless offline embedder for Chroma (char n-gram hashing, L2-normalized)."""

    def __init__(self, n_features: int = 1024):
        self.vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=n_features,
                                     alternate_sign=False, norm="l2")

    def __call__(self, texts: Iterable[str]) -> List[List[float]]:
        X = self.vec.transform([expand_text(t) for t in texts])
        return X.toarray().astype(np.float32).tolist()


# --------------------------------------------------------------------------------------
# Visual memory
# --------------------------------------------------------------------------------------
class VisualMemory:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.db_path = self.run_dir / "run_memory.sqlite"
        self.chroma_path = self.run_dir / "chroma"
        self.retriever = MultilingualHybridRetriever()
        self.embedder = HashingEmbedder()
        self.events = pd.DataFrame()
        self._collection = None
        self.backend = "hybrid-tfidf"
        self.chroma_error = ""
        self.last_latency_ms = 0.0

    # ------------------------------------------------------------------ build
    def build(self, events_df: pd.DataFrame, summary_df: Optional[pd.DataFrame] = None,
              windows_df: Optional[pd.DataFrame] = None, object_states: Optional[Dict] = None) -> "VisualMemory":
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.events = events_df.reset_index(drop=True) if events_df is not None else pd.DataFrame()
        self._write_sqlite(summary_df, windows_df, object_states)
        docs = [event_document(r) for r in self.events.to_dict("records")] if not self.events.empty else []
        ids = self.events["event_id"].astype(str).tolist() if not self.events.empty else []
        self.retriever.fit(docs, ids)
        self._index_chroma(docs, ids)
        return self

    def _write_sqlite(self, summary_df, windows_df, object_states) -> None:
        try:
            with sqlite3.connect(self.db_path) as con:
                ev = self.events if len(self.events.columns) else pd.DataFrame(columns=["event_id"])
                ev.to_sql("events", con, if_exists="replace", index=False)
                if summary_df is not None:
                    summary_df.to_sql("object_summary", con, if_exists="replace", index=False)
                if windows_df is not None:
                    windows_df.to_sql("anomaly_windows", con, if_exists="replace", index=False)
                if object_states is not None:
                    pd.DataFrame([{"object_label": k, "state_json": json.dumps(v, ensure_ascii=False)}
                                  for k, v in object_states.items()], columns=["object_label", "state_json"]
                                 ).to_sql("object_states", con, if_exists="replace", index=False)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("SQLite write failed: %s", exc)

    def _index_chroma(self, docs: List[str], ids: List[str]) -> None:
        self._collection = None
        if not CHROMA_AVAILABLE or os.getenv("WTHPD_DISABLE_CHROMA") == "1":
            self.backend = "hybrid-tfidf"
            self.chroma_error = "" if CHROMA_AVAILABLE else "chromadb not installed"
            return
        try:
            client = chromadb.PersistentClient(path=str(self.chroma_path),
                                               settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True))
            try:
                client.delete_collection("wthpd_events")
            except Exception:
                pass
            col = client.create_collection("wthpd_events", embedding_function=None,
                                           metadata={"hnsw:space": "cosine"})
            if docs:
                metas = []
                for r in self.events.to_dict("records"):
                    metas.append({
                        "event_id": str(r.get("event_id", "")), "timestamp_str": str(r.get("timestamp_str", "")),
                        "event_type": str(r.get("event_type", "")), "keyframe_path": str(r.get("keyframe_path", "") or ""),
                        "confidence": float(r.get("confidence", 0.0) or 0.0),
                        "location_summary": str(r.get("location_summary", "") or ""),
                    })
                col.add(ids=ids, documents=docs, metadatas=metas, embeddings=self.embedder(docs))
            self._collection = col
            self.backend = "chromadb + hybrid-tfidf"
            self.chroma_error = ""
        except Exception as exc:  # pragma: no cover - platform specific
            log.warning("ChromaDB unavailable, using hybrid retriever only: %s", exc)
            self._collection = None
            self.backend = "hybrid-tfidf"
            self.chroma_error = str(exc)[:200]

    # ------------------------------------------------------------------ search
    def search(self, query: str, k: int = 8) -> List[Dict]:
        t0 = time.perf_counter()
        if self.events.empty or not self.retriever.fitted:
            self.last_latency_ms = (time.perf_counter() - t0) * 1000
            return []
        hyb = self.retriever.scores(query)
        combined = hyb.copy()
        chroma_sim = np.zeros_like(hyb)
        if self._collection is not None:
            try:
                n = min(max(k * 3, 10), len(self.events))
                res = self._collection.query(query_embeddings=self.embedder([query]), n_results=n)
                pos = {eid: i for i, eid in enumerate(self.retriever.ids)}
                for eid, dist in zip(res["ids"][0], res["distances"][0]):
                    if eid in pos:
                        chroma_sim[pos[eid]] = max(0.0, 1.0 - float(dist))
                combined = 0.6 * hyb + 0.4 * chroma_sim
            except Exception as exc:  # pragma: no cover
                log.warning("Chroma query failed: %s", exc)
        order = np.argsort(-combined)[:k]
        out: List[Dict] = []
        for rank, i in enumerate(order):
            row = self.events.iloc[int(i)].to_dict()
            row.update(score=round(float(combined[i]), 4), hybrid_score=round(float(hyb[i]), 4),
                       chroma_score=round(float(chroma_sim[i]), 4), rank=rank + 1)
            out.append(row)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return out

    # ------------------------------------------------------------------ inspection
    def sql(self, query: str) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as con:
            return pd.read_sql_query(query, con)

    def inspect(self, limit: int = 8) -> Dict:
        info: Dict = {"backend": self.backend, "chroma_available": CHROMA_AVAILABLE,
                      "chroma_error": self.chroma_error, "db_path": str(self.db_path), "tables": {}}
        try:
            with sqlite3.connect(self.db_path) as con:
                names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                for nm in names:
                    info["tables"][nm] = int(con.execute(f'SELECT COUNT(*) FROM "{nm}"').fetchone()[0])
        except Exception as exc:  # pragma: no cover
            info["sqlite_error"] = str(exc)
        if self._collection is not None:
            try:
                info["vector_count"] = int(self._collection.count())
                peek = self._collection.get(limit=limit, include=["documents", "metadatas"])
                info["vector_sample"] = [
                    {"id": i, "document": d, **(m or {})} for i, d, m in zip(peek["ids"], peek["documents"], peek["metadatas"])
                ]
            except Exception as exc:  # pragma: no cover
                info["vector_error"] = str(exc)
        else:
            info["vector_count"] = len(self.retriever.ids)
            info["vector_sample"] = [
                {"id": r["event_id"], "document": event_document(r)} for r in self.events.head(limit).to_dict("records")
            ]
        return info
