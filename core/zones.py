"""
Stage 3a — Smart zone resolution.

Priority when assigning a (cx, cy) point to a zone:
    1. user-defined custom zones (sidebar, normalized [x1,y1,x2,y2]);
    2. auto-inferred `Desk Zone` (smoothed COCO *dining table* box + 10 % padding);
    3. `Entrance/Edge` band at the frame border;
    4. coarse spatial regions (`Left Area`, `Center Area` / `Center/Desk Area`, `Right Area`).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from config.settings import ZONE_AR

DESK_PADDING = 0.10
DESK_SURFACE_ALLOWANCE = 0.40
EDGE_BAND = 0.05


@dataclass
class Zone:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    kind: str = "custom"  # "desk" | "custom" | "region"
    name_ar: str = ""

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def to_dict(self) -> Dict:
        return asdict(self)


def zone_ar(name: str) -> str:
    """Arabic display name for a zone (custom zones keep their English name)."""
    if not name:
        return ZONE_AR["Unknown"]
    if name.startswith("Inside "):
        return f"داخل {name[7:]}"
    return ZONE_AR.get(name, name)


def parse_custom_zones(text: str) -> List[Dict]:
    """Parse sidebar text like ``Desk Zone: 0.2, 0.45, 0.8, 0.9`` (one zone per line)."""
    zones: List[Dict] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^\s*([^:\[]+?)\s*[:=]?\s*\[?\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]?\s*$", line)
        if not m:
            continue
        name = m.group(1).strip()
        x1, y1, x2, y2 = (float(m.group(i)) for i in range(2, 6))
        if max(x1, y1, x2, y2) > 1.0:  # tolerate percentages
            x1, y1, x2, y2 = (v / 100.0 for v in (x1, y1, x2, y2))
        x1, x2 = sorted((min(max(x1, 0.0), 1.0), min(max(x2, 0.0), 1.0)))
        y1, y2 = sorted((min(max(y1, 0.0), 1.0), min(max(y2, 0.0), 1.0)))
        if x2 - x1 < 0.01 or y2 - y1 < 0.01:
            continue
        zones.append({"name": name, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return zones


class ZoneManager:
    """Maintains the desk zone estimate + custom zones and assigns points to zones."""

    def __init__(self, custom_zones: Optional[Sequence[Dict]] = None, ema: float = 0.15):
        self.custom: List[Zone] = [
            Zone(name=z["name"], x1=float(z["x1"]), y1=float(z["y1"]), x2=float(z["x2"]),
                 y2=float(z["y2"]), kind="custom", name_ar=z.get("name_ar", z["name"]))
            for z in (custom_zones or [])
        ]
        self._desk_box: Optional[np.ndarray] = None
        self._desk_obs = 0
        self._ema = ema
        self.desk_zone: Optional[Zone] = None

    # -- desk -------------------------------------------------------------------------
    def observe_desk(self, x1: float, y1: float, x2: float, y2: float) -> None:
        box = np.array([x1, y1, x2, y2], dtype=float)
        if self._desk_box is None:
            self._desk_box = box
        else:
            self._desk_box = self._ema * box + (1 - self._ema) * self._desk_box
        self._desk_obs += 1
        if self._desk_obs >= 2:
            self.desk_zone = self._padded(self._desk_box)

    @staticmethod
    def _padded(box: np.ndarray) -> Zone:
        x1, y1, x2, y2 = box.tolist()
        pw, ph = (x2 - x1) * DESK_PADDING, (y2 - y1) * DESK_PADDING
        # Objects *resting on* the desk (laptop screens, bottles) rise above the table-top
        # box, so the top edge gets an extra surface allowance on top of the 10 % padding.
        top = max(ph, (y2 - y1) * DESK_SURFACE_ALLOWANCE)
        return Zone("Desk Zone", max(0.0, x1 - pw), max(0.0, y1 - top), min(1.0, x2 + pw),
                    min(1.0, y2 + ph), kind="desk", name_ar=ZONE_AR["Desk Zone"])

    def finalize_from_tracks(self, tracks_df: pd.DataFrame, width: int, height: int) -> None:
        """Robust final desk zone: per-coordinate median of all desk detections."""
        if tracks_df is None or tracks_df.empty:
            return
        desk = tracks_df[tracks_df["class_name"] == "desk"]
        if len(desk) < 2:
            return
        # Use the most persistent desk track to avoid side tables polluting the median.
        main = desk["object_label"].value_counts().idxmax()
        d = desk[desk["object_label"] == main]
        box = np.array([
            d["x1"].median() / width, d["y1"].median() / height,
            d["x2"].median() / width, d["y2"].median() / height,
        ])
        self._desk_box = box
        self._desk_obs = max(self._desk_obs, len(d))
        self.desk_zone = self._padded(box)

    # -- assignment -------------------------------------------------------------------
    def assign(self, x: float, y: float) -> str:
        for z in self.custom:
            if z.contains(x, y):
                return z.name
        if self.desk_zone is not None and self.desk_zone.contains(x, y):
            return "Desk Zone"
        if x < EDGE_BAND or x > 1 - EDGE_BAND or y < EDGE_BAND or y > 1 - EDGE_BAND:
            return "Entrance/Edge"
        if x < 1 / 3:
            return "Left Area"
        if x > 2 / 3:
            return "Right Area"
        return "Center Area" if self.desk_zone is not None else "Center/Desk Area"

    def assign_df(self, tracks_df: pd.DataFrame) -> pd.DataFrame:
        if tracks_df is None or tracks_df.empty:
            return tracks_df
        out = tracks_df.copy()
        out["zone"] = [self.assign(x, y) for x, y in zip(out["cx_norm"], out["cy_norm"])]
        return out

    @property
    def drawable(self) -> List[Zone]:
        zs: List[Zone] = []
        if self.desk_zone is not None:
            zs.append(self.desk_zone)
        zs.extend(self.custom)
        return zs

    def to_dict(self) -> Dict:
        return {
            "desk_zone": self.desk_zone.to_dict() if self.desk_zone else None,
            "custom": [z.to_dict() for z in self.custom],
        }

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> "ZoneManager":
        d = d or {}
        zm = cls(custom_zones=d.get("custom") or [])
        dz = d.get("desk_zone")
        if dz:
            zm.desk_zone = Zone(**dz)
            zm._desk_box = np.array([dz["x1"], dz["y1"], dz["x2"], dz["y2"]])
            zm._desk_obs = 99
        return zm
