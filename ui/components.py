"""Reusable HTML components: header, KPI ribbon, bilingual timeline cards, AI response matrix."""
from __future__ import annotations

from typing import Dict, List, Optional

import streamlit as st

from config.settings import APP_TAGLINE_AR, APP_TAGLINE_EN, EVENT_AR, EVENT_COLORS_HEX, EVENT_ICONS
from ui.theme import auto_dir, esc, is_arabic, rtl


def section(title_en: str, title_ar: str = "") -> None:
    ar = f'<span class="ar" dir="rtl">{esc(title_ar)}</span>' if title_ar else ""
    st.markdown(f'<div class="w-section">{esc(title_en)}{ar}</div>', unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.markdown(
        f'<div class="w-brand">WTHPD? — What Happened?</div>'
        f'<div class="w-brand-sub">{esc(APP_TAGLINE_EN)}</div>'
        f'<div class="w-brand-sub" dir="rtl" style="text-align:right;font-family:Cairo">{esc(APP_TAGLINE_AR)}</div>',
        unsafe_allow_html=True,
    )


def header(source: Optional[str] = None, run_id: str = "", engine_chip: str = "", cached: bool = False) -> None:
    chips = ['<span class="w-chip live">● CPU PIPELINE ONLINE</span>']
    if source:
        chips.append(f'<span class="w-chip">{"🧪 INTERACTIVE ROOM DEMO" if source == "demo" else "🎬 UPLOADED VIDEO"}</span>')
    if run_id:
        chips.append(f'<span class="w-chip">RUN {esc(run_id)}</span>')
    if cached:
        chips.append('<span class="w-chip">⚡ CACHED ARTIFACTS</span>')
    if engine_chip:
        chips.append(f'<span class="w-chip">{esc(engine_chip)}</span>')
    st.markdown(
        f"""<div class="w-hero">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap">
              <div><div class="w-title">WTHPD? — What Happened?</div>
                   <div class="w-subtitle">Spatial-Temporal Video Intelligence · Detection ➔ Tracking ➔ Events ➔ Analytics ➔ ML Anomalies ➔ Bilingual Visual QA</div></div>
              <div dir="rtl" style="text-align:right;font-family:Cairo;color:#CBD5E1;font-size:1.05rem;font-weight:700">إيه اللي حصل؟<br>
                   <span style="font-size:.8rem;color:#94A3B8;font-weight:400">ذكاء اصطناعي يفهم اللي حصل في الفيديو</span></div>
            </div>
            <div style="margin-top:10px">{''.join(chips)}</div></div>""",
        unsafe_allow_html=True,
    )


def kpi_card(label_en: str, label_ar: str, value: str, sub: str = "", alert: bool = False) -> str:
    return (f'<div class="w-kpi{" alert" if alert else ""}"><span class="lbl">{esc(label_en)}</span>'
            f'<span class="lbl-ar" dir="rtl">{esc(label_ar)}</span>'
            f'<div class="val{" small" if len(str(value)) > 7 else ""}">{esc(value)}</div>'
            f'<div class="sub">{esc(sub)}</div></div>')


def kpi_ribbon(kpis: Dict, meta: Dict) -> None:
    cols = st.columns(5)
    cards = [
        kpi_card("Duration", "مدة الفيديو", kpis.get("duration_str", "—"),
                 f"{kpis.get('processed_fps', 0):g} FPS processed · {kpis.get('native_fps', 0):g} native"),
        kpi_card("Tracked Objects", "العناصر المتتبعة", str(kpis.get("unique_objects", 0)), "stable tracks (≥0.6 s)"),
        kpi_card("Semantic Events", "الأحداث المستخرجة", str(kpis.get("events", 0)), "debounced FSM events"),
        kpi_card("Unusual Events", "أحداث غير معتادة", f"⚠️ {kpis.get('unusual', 0)}", "ML anomaly alerts",
                 alert=kpis.get("unusual", 0) > 0),
        kpi_card("Most Active Object", "أكثر عنصر نشاطًا", kpis.get("most_active", "—"), str(meta.get("model", ""))),
    ]
    for c, html_ in zip(cols, cards):
        c.markdown(html_, unsafe_allow_html=True)


def summary_banner(en: str, ar: str) -> None:
    st.markdown(
        f'<div class="w-summary"><h4>🧠 What Happened? — Executive Summary</h4><p>{esc(en)}</p>'
        f'<h4 dir="rtl" style="text-align:right;margin-top:12px;font-family:Cairo">ملخص ما حدث في الفيديو</h4>'
        f'{rtl(ar, "w-ar")}</div>',
        unsafe_allow_html=True,
    )


def event_badge(etype: str) -> str:
    color = EVENT_COLORS_HEX.get(etype, "#94A3B8")
    icon = EVENT_ICONS.get(etype, "•")
    label = "ANOMALY" if etype == "UNUSUAL_EVENT" else etype
    return f'<span class="w-badge" style="background:{color}">{icon} {esc(label)}</span>'


def event_card(ev: Dict) -> str:
    etype = str(ev.get("event_type", ""))
    color = EVENT_COLORS_HEX.get(etype, "#38BDF8")
    anom = bool(ev.get("is_anomaly"))
    sec = f' → <span class="w-obj">{esc(ev.get("secondary_object"))}</span>' if ev.get("secondary_object") else ""
    anom_html = f'<span class="w-anom">⚠️ {float(ev.get("anomaly_score", 0)):.0f}%</span>' if anom else ""
    conf_html = "" if etype == "UNUSUAL_EVENT" else f'<span class="w-conf">{float(ev.get("confidence", 0)) * 100:.0f}%</span>'
    return (
        f'<div class="w-event{" anom" if anom else ""}" style="border-left-color:{color}">'
        f'<div class="head"><span class="w-ts">{esc(ev.get("timestamp_str"))}</span>{event_badge(etype)}'
        f'<span class="w-obj">{esc(ev.get("primary_object"))}</span>{sec}'
        f'{conf_html}{anom_html}'
        f'<span class="w-muted" style="margin-left:auto">{esc(ev.get("event_id"))} · {esc(EVENT_AR.get(etype, ""))}</span></div>'
        f'<div class="en">{esc(ev.get("description_en"))}</div>'
        f'<div class="ar" dir="rtl">{esc(ev.get("description_ar"))}</div></div>'
    )


def response_matrix(res, show_trace: bool = True) -> None:
    """Two-column AI Response Matrix: answer card + annotated evidence keyframe."""
    left, right = st.columns([1.1, 1])
    with left:
        q_html = auto_dir(f"❓ {res.question}", "q")
        a_html = auto_dir(res.answer, "a")
        trace = "".join(f"<div>› {esc(t)}</div>" for t in res.reasoning) if show_trace else ""
        st.markdown(
            f'<div class="w-answer">{q_html}{a_html}'
            f'<div class="w-pills">'
            f'<span class="w-pill time"><b>⏱ Timestamp</b>{esc(res.timestamp)}</span>'
            f'<span class="w-pill loc"><b>📍 Location</b>{esc(res.location)}</span>'
            f'<span class="w-pill conf"><b>✔ Confidence</b>{res.confidence}%</span>'
            f'<span class="w-pill"><b>🎞 Event</b>{esc(res.best_event_id or "—")}</span>'
            f'<span class="w-pill engine"><b>⚙ Engine</b>{esc(res.engine)}</span>'
            f'<span class="w-pill"><b>⚡</b>{res.latency_ms:.0f} ms</span></div>'
            f'<div class="w-trace"><div style="color:#C4B5FD">Reasoning trace · مسار الاستدلال</div>{trace}</div></div>',
            unsafe_allow_html=True,
        )
    with right:
        if res.keyframe_path:
            st.image(res.keyframe_path, caption=f"Annotated evidence keyframe · {res.best_event_id or ''} · {res.timestamp}",
                     width="stretch")
        else:
            st.info("No evidence frame available for this answer.")
        if res.retrieved:
            with st.expander(f"🔎 Top-{len(res.retrieved)} retrieved memories"):
                for r in res.retrieved:
                    st.markdown(f"`{r['event_id']}` · **{r['timestamp_str']}** · {r['event_type']} · {r['primary_object']} "
                                f"— score `{r.get('score', 0):.3f}`")


def history_item(res) -> str:
    dir_attr = ' dir="rtl" style="text-align:right;font-family:Cairo"' if is_arabic(res.question) else ""
    return (f'<div class="w-history"{dir_attr}><b>{esc(res.question)}</b><br>{esc(res.answer[:240])}'
            f'{"…" if len(res.answer) > 240 else ""}<br><span class="w-muted">{esc(res.timestamp)} · {esc(res.location)} · '
            f'{res.confidence}% · {esc(res.engine)}</span></div>')
