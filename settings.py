"""
WTHPD? — Global configuration.

Every threshold, class mapping, preset, color and bilingual label used across the
pipeline lives here so that the behaviour of the whole system can be tuned from a
single place (and so that the content hash used for artifact caching is stable).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RUNS_DIR: Path = Path(os.getenv("WTHPD_RUNS_DIR", str(DATA_DIR / "runs")))
UPLOADS_DIR: Path = DATA_DIR / "uploads"

APP_NAME = "WTHPD?"
APP_TAGLINE_EN = "What Happened? — AI That Understands What Happened"
APP_TAGLINE_AR = "إيه اللي حصل؟ — ذكاء اصطناعي يفهم اللي حصل في الفيديو"
PIPELINE_VERSION = "1.0.0"

# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
DEFAULT_MODEL = "yolo11n.pt"
FALLBACK_MODEL = "yolov8n.pt"
TRACKER_CFG = "bytetrack.yaml"

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"
PREFERRED_OLLAMA_MODELS = ["llama3.2", "qwen2.5", "mistral", "gemma2"]

# --------------------------------------------------------------------------------------
# COCO classes
# --------------------------------------------------------------------------------------
INDOOR_CLASS_IDS: List[int] = [0, 24, 26, 28, 39, 41, 56, 60, 63, 64, 66, 67, 73]

CLASS_ALIASES: Dict[str, str] = {
    "dining table": "desk",
    "cell phone": "phone",
}

PORTABLE_OBJECTS = {"laptop", "phone", "book", "bottle", "cup", "mouse", "keyboard"}
CONTAINERS = {"backpack", "handbag", "suitcase"}
STATIC_FURNITURE = {"desk", "chair", "couch", "bed", "tv", "refrigerator"}
# Objects a person can "interact" with (spec list + other portable items).
INTERACTABLE = PORTABLE_OBJECTS | CONTAINERS


def normalize_class(name: str) -> str:
    """Map raw COCO names to the WTHPD? semantic vocabulary (dining table → desk …)."""
    name = (name or "").strip().lower()
    return CLASS_ALIASES.get(name, name)


# Bilingual object names (Arabic, keeps the English id visible next to it).
CLASS_AR: Dict[str, str] = {
    "person": "الشخص",
    "laptop": "اللابتوب",
    "phone": "الموبايل",
    "backpack": "الحقيبة",
    "handbag": "شنطة اليد",
    "suitcase": "شنطة السفر",
    "book": "الكتاب",
    "bottle": "الزجاجة",
    "cup": "الكوب",
    "mouse": "الماوس",
    "keyboard": "الكيبورد",
    "desk": "المكتب",
    "chair": "الكرسي",
}

ZONE_AR: Dict[str, str] = {
    "Desk Zone": "منطقة المكتب",
    "Center/Desk Area": "منطقة الوسط/المكتب",
    "Center Area": "المنطقة الوسطى",
    "Left Area": "المنطقة اليسرى",
    "Right Area": "المنطقة اليمنى",
    "Entrance/Edge": "المدخل/حافة الكادر",
    "Unknown": "غير معروف",
}

EVENT_AR: Dict[str, str] = {
    "DETECTED": "تم رصد العنصر",
    "INTERACTION": "تفاعل مع العنصر",
    "MOVED": "تحرك العنصر",
    "ZONE_CHANGED": "انتقال بين المناطق",
    "CONTAINED": "وُضع داخل الحقيبة / احتواء",
    "TAKEN_BY_PERSON": "أخذه الشخص معه",
    "DISAPPEARED": "اختفاء العنصر",
    "PERSON_EXITED": "مغادرة الشخص",
    "UNUSUAL_EVENT": "حدث غير معتاد",
}

EVENT_ICONS: Dict[str, str] = {
    "DETECTED": "🎯",
    "INTERACTION": "🤝",
    "MOVED": "↗️",
    "ZONE_CHANGED": "🧭",
    "CONTAINED": "🎒",
    "TAKEN_BY_PERSON": "✋",
    "DISAPPEARED": "👻",
    "PERSON_EXITED": "🚪",
    "UNUSUAL_EVENT": "⚠️",
}

# --------------------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------------------
PALETTE = {
    "bg": "#0B0F19",
    "card": "#13192B",
    "card_2": "#182036",
    "border": "#1E293B",
    "blue": "#3B82F6",
    "sky": "#38BDF8",
    "violet": "#8B5CF6",
    "purple": "#A855F7",
    "emerald": "#10B981",
    "rose": "#F43F5E",
    "amber": "#F59E0B",
    "pink": "#F472B6",
    "cyan": "#22D3EE",
    "slate": "#64748B",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
}

# Categorical series colors (validated for the dark chart surface #13192B with the
# dataviz palette validator: lightness band, chroma, CVD ΔE ≥ 8, normal-vision ΔE ≥ 15).
# Six identity hues in fixed order; rarer classes fold into neutral slate tones and are
# always direct-labeled (object ids) so identity never depends on color alone.
CLASS_COLORS_HEX: Dict[str, str] = {
    "person": "#0EA5E9",
    "laptop": "#A855F7",
    "phone": "#EC4899",
    "backpack": "#D97706",
    "book": "#10B981",
    "bottle": "#0891B2",
    "handbag": "#B45309",
    "suitcase": "#B45309",
    "cup": "#7C8BA1",
    "mouse": "#7C8BA1",
    "keyboard": "#7C8BA1",
    "desk": "#64748B",
    "chair": "#64748B",
}
_FALLBACK_HEX = ["#7C8BA1", "#64748B", "#94A3B8"]

EVENT_COLORS_HEX: Dict[str, str] = {
    "DETECTED": "#38BDF8",
    "INTERACTION": "#8B5CF6",
    "MOVED": "#F59E0B",
    "ZONE_CHANGED": "#22D3EE",
    "CONTAINED": "#A855F7",
    "TAKEN_BY_PERSON": "#F472B6",
    "DISAPPEARED": "#94A3B8",
    "PERSON_EXITED": "#10B981",
    "UNUSUAL_EVENT": "#F43F5E",
}


def class_color_hex(cls: str) -> str:
    cls = normalize_class(cls)
    if cls in CLASS_COLORS_HEX:
        return CLASS_COLORS_HEX[cls]
    idx = int(hashlib.md5(cls.encode()).hexdigest(), 16) % len(_FALLBACK_HEX)
    return _FALLBACK_HEX[idx]


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def class_color_bgr(cls: str) -> Tuple[int, int, int]:
    return hex_to_bgr(class_color_hex(cls))


# --------------------------------------------------------------------------------------
# CPU presets
# --------------------------------------------------------------------------------------
PRESETS: Dict[str, Dict[str, int]] = {
    "Fast (4 FPS, 480px)": {"target_fps": 4, "imgsz": 480},
    "Balanced (6 FPS, 640px)": {"target_fps": 6, "imgsz": 640},
    "Detailed (10 FPS, 640px)": {"target_fps": 10, "imgsz": 640},
}
DEFAULT_PRESET = "Fast (4 FPS, 480px)"

ANOMALY_MODELS = {"Isolation Forest": "isolation_forest", "One-Class SVM": "one_class_svm"}

REASONING_MODES = {
    "Auto (Gemini ➔ Ollama ➔ Smart Offline)": "auto",
    "Google Gemini API": "gemini",
    "Local Ollama": "ollama",
    "Offline Deterministic Engine": "offline",
}


# --------------------------------------------------------------------------------------
# Thresholds
# --------------------------------------------------------------------------------------
@dataclass
class EventConfig:
    """Thresholds of the Spatial-Temporal event FSM (all distances are normalized 0..1)."""

    detected_min_sec: float = 0.6
    interaction_min_sec: float = 0.8
    interaction_gap: float = 0.04          # bbox edge gap that counts as "touching"
    move_window_sec: float = 1.0
    move_thresh: float = 0.045
    move_merge_gap_sec: float = 1.5
    zone_stable_sec: float = 0.6
    zone_cooldown_sec: float = 2.0
    interaction_cooldown_sec: float = 3.0
    containment_missing_sec: float = 1.2
    containment_lookback_sec: float = 1.5
    containment_activity_sec: float = 4.0  # "recently moved / interacted" window
    containment_iou: float = 0.03
    containment_dist: float = 0.15
    taken_person_gap: float = 0.05
    disappear_sec: float = 2.0
    edge_margin: float = 0.12
    stitch_max_gap_sec: float = 2.5
    stitch_max_dist: float = 0.08


@dataclass
class AnomalyConfig:
    window_sec: float = 3.0
    step_sec: float = 1.5
    contamination: float = 0.1
    nu: float = 0.1
    threshold: float = 55.0      # 0..100 anomaly score threshold
    min_spike_z: float = 1.0     # top positive feature z needed to explain a flag


ANOMALY_FEATURES: List[str] = [
    "mean_velocity",
    "max_velocity",
    "portable_obj_displacement",
    "active_objects",
    "event_count",
    "interaction_count",
    "containment_count",
    "disappearance_count",
    "zone_leave_count",
]

FEATURE_LABELS: Dict[str, Tuple[str, str]] = {
    "mean_velocity": ("Mean motion velocity", "متوسط سرعة الحركة"),
    "max_velocity": ("Peak motion velocity", "أقصى سرعة حركة"),
    "portable_obj_displacement": ("Portable object displacement", "إزاحة العناصر المحمولة"),
    "active_objects": ("Active objects", "عدد العناصر النشطة"),
    "event_count": ("Event density", "كثافة الأحداث"),
    "interaction_count": ("Person-object interactions", "تفاعلات الشخص مع العناصر"),
    "containment_count": ("Containment / pick-up", "احتواء / أخذ عنصر"),
    "disappearance_count": ("Disappearances / exits", "اختفاء / مغادرة"),
    "zone_leave_count": ("Zone departures", "مغادرة المناطق"),
}


@dataclass
class PipelineConfig:
    """User-selectable pipeline configuration (hashed for artifact caching)."""

    model_name: str = DEFAULT_MODEL
    target_fps: float = 4.0
    imgsz: int = 480
    conf_thresh: float = 0.30
    all_classes: bool = False
    anomaly_model: str = "isolation_forest"
    custom_zones: List[Dict] = field(default_factory=list)
    move_thresh: float = 0.045
    max_output_width: int = 960

    # --- cache keys -----------------------------------------------------------------
    def inference_key(self) -> Dict:
        """Parameters that change Stage 1–2 output (YOLO + ByteTrack)."""
        return {
            "v": PIPELINE_VERSION,
            "model": self.model_name,
            "fps": float(self.target_fps),
            "imgsz": int(self.imgsz),
            "conf": round(float(self.conf_thresh), 3),
            "all": bool(self.all_classes),
            "w": int(self.max_output_width),
        }

    def analysis_key(self) -> str:
        """Parameters that change Stage 3–6 output only (no re-inference needed)."""
        payload = {
            "v": PIPELINE_VERSION,
            "anomaly": self.anomaly_model,
            "zones": self.custom_zones,
            "move": round(float(self.move_thresh), 4),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> "PipelineConfig":
        d = dict(d or {})
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})

    def event_config(self) -> EventConfig:
        return EventConfig(move_thresh=float(self.move_thresh))


TRAIL_LENGTH = 15
EMA_ALPHA = 0.4
KEYFRAME_MAX_WIDTH = 1280
