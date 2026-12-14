"""
WTHPD? — What Happened?  ·  Futuristic bilingual Streamlit dashboard.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

try:  # optional .env support
    from dotenv import load_dotenv  # noqa: E402

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover
    pass

from config.settings import (  # noqa: E402
    ANOMALY_MODELS,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_PRESET,
    EVENT_AR,
    FALLBACK_MODEL,
    PRESETS,
    REASONING_MODES,
    RUNS_DIR,
    UPLOADS_DIR,
    PipelineConfig,
)
from core.pipeline import (  # noqa: E402
    PipelineResult,
    build_memory,
    frame_source_for,
    list_runs,
    load_run,
    reanalyze,
    run_demo_pipeline,
    run_video_pipeline,
)
from core.query_engine import QueryEngine, ollama_models  # noqa: E402
from core.tracker import draw_annotations, rows_to_detections, ultralytics_available  # noqa: E402
from core.video_processor import fmt_ts, save_upload  # noqa: E402
from core.zones import ZoneManager, parse_custom_zones  # noqa: E402
from ui import charts  # noqa: E402
from ui.components import (  # noqa: E402
    event_card,
    header,
    history_item,
    kpi_card,
    kpi_ribbon,
    response_matrix,
    section,
    sidebar_brand,
    summary_banner,
)
from ui.theme import esc, inject_theme, rtl  # noqa: E402

st.set_page_config(page_title="WTHPD? — What Happened?", page_icon="🎯", layout="wide",
                   initial_sidebar_state="expanded")
inject_theme()

QUICK_QUESTIONS = [
    ("Where was the laptop last seen?", "اللابتوب اتشاف فين آخر مرة؟"),
    ("What happened to the phone?", "إيه اللي حصل للموبايل؟"),
    ("When did the laptop move?", "إمتى اللابتوب اتحرك؟"),
    ("What changed during the video?", "إيه اللي اتغير خلال الفيديو؟"),
    ("What happened after the person left?", "إيه اللي حصل بعد ما الشخص مشي؟"),
    ("What unusual events happened?", "إيه الأحداث غير الطبيعية اللي حصلت؟"),
    ("Which object moved the most?", "إيه أكتر عنصر اتحرك في الفيديو؟"),
]

ss = st.session_state
for k, v in {"result": None, "history": [], "pending_q": None, "last_error": ""}.items():
    ss.setdefault(k, v)


# --------------------------------------------------------------------------------------
# Cached resources (never re-run inference on tab switches / questions)
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False, max_entries=8)
def get_memory(run_dir: str, analysis_key: str, _result: PipelineResult):
    return build_memory(_result)


@st.cache_resource(show_spinner=False, max_entries=4)
def get_frame_source(run_id: str, source: str, meta_json: str):
    return frame_source_for(source, json.loads(meta_json))


@st.cache_data(show_spinner=False, ttl=30)
def cached_ollama_models(url: str) -> List[str]:
    return ollama_models(url)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_heatmap(run_dir: str, analysis_key: str, _result: PipelineResult) -> np.ndarray:
    an = _result.analytics
    return charts.heatmap_overlay(an.heatmap(), _result.background_path, int(_result.meta["width"]), int(_result.meta["height"]))


def query_engine(res: PipelineResult) -> QueryEngine:
    mem = get_memory(str(res.run_dir), res.config.analysis_key(), res)
    return QueryEngine(mem, res.events_df, res.summary_df, res.object_states, res.windows_df, res.meta,
                       (res.narrative_en, res.narrative_ar), res.background_path, res.anomaly_info)


# --------------------------------------------------------------------------------------
# Sidebar control center
# --------------------------------------------------------------------------------------
with st.sidebar:
    sidebar_brand()
    st.markdown("---")
    st.markdown("**🎬 Video Input · رفع الفيديو**")
    uploaded = st.file_uploader("Upload video (MP4 · AVI · MOV · MKV)", type=["mp4", "avi", "mov", "mkv"],
                                label_visibility="collapsed")
    process_clicked = st.button("🚀 Process Video", type="primary", disabled=uploaded is None, width="stretch")
    demo_clicked = st.button("🧪 Load Interactive Room Demo (Instant)", width="stretch")
    st.caption("A 60 s simulated desk scenario fed through the real Stage 3–6 engines "
               "(events, analytics, anomalies, memory, Q&A) — no upload needed.")

    st.markdown("---")
    st.markdown("**⚙️ CPU Performance · الأداء**")
    preset_name = st.selectbox("CPU Performance Preset", list(PRESETS), index=list(PRESETS).index(DEFAULT_PRESET))
    conf = st.slider("Detection confidence", 0.10, 0.80, 0.30, 0.05)
    all_classes = st.toggle("Track all 80 COCO classes", value=False, help="Off = indoor focus (person, laptop, phone, bags, …)")
    anomaly_label = st.selectbox("ML Anomaly Model", list(ANOMALY_MODELS))
    with st.expander("Advanced · متقدم"):
        model_name = st.selectbox("Detector weights", [DEFAULT_MODEL, FALLBACK_MODEL])
        move_thresh = st.slider("Move threshold (normalized / 1 s)", 0.02, 0.12, 0.045, 0.005)
        zones_text = st.text_area("Custom zones (name: x1, y1, x2, y2 normalized)", value="",
                                  placeholder="Desk Zone: 0.15, 0.45, 0.80, 0.85\nDoor: 0.0, 0.1, 0.1, 0.8", height=90)

    st.markdown("---")
    st.markdown("**🧠 AI Reasoning Engine · Ask WTHPD?**")
    mode_label = st.radio("Engine", list(REASONING_MODES), index=0, label_visibility="collapsed")
    mode = REASONING_MODES[mode_label]
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    ollama_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
    ollama_model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    if mode in ("auto", "gemini"):
        k = st.text_input("Gemini API key (overrides .env)", type="password", value="",
                          placeholder="set" if gemini_key else "GEMINI_API_KEY")
        gemini_key = k.strip() or gemini_key
        st.caption(("🟢 Gemini key configured" if gemini_key else "⚪ No Gemini key") + " · gemini-2.5-flash (REST)")
    if mode in ("auto", "ollama"):
        ollama_url = st.text_input("Ollama base URL", value=ollama_url)
        models = cached_ollama_models(ollama_url)
        if models:
            default_idx = next((i for i, m in enumerate(models) if m.split(":")[0] == ollama_model.split(":")[0]), 0)
            ollama_model = st.selectbox("Ollama model", models, index=default_idx)
            st.caption(f"🟢 Ollama online · {len(models)} model(s)")
        else:
            st.caption("⚪ Ollama not reachable — will fall back to the Smart Offline engine")
    attach_image = st.toggle("Attach evidence keyframe to Gemini", value=True)

    runs = list_runs()
    if runs:
        st.markdown("---")
        st.markdown("**🗂 Cached runs**")
        labels = [f"{r['run_id']} · {r['source']} · {r['duration']}" for r in runs]
        pick = st.selectbox("Reload a previous run", ["—"] + labels, label_visibility="collapsed")
        if pick != "—" and st.button("📂 Open run", width="stretch"):
            r = runs[labels.index(pick)]
            loaded = load_run(Path(r["path"]))
            if loaded:
                ss.result, ss.history = loaded, []
                st.rerun()

preset = PRESETS[preset_name]
cfg = PipelineConfig(
    model_name=model_name, target_fps=float(preset["target_fps"]), imgsz=int(preset["imgsz"]), conf_thresh=float(conf),
    all_classes=bool(all_classes), anomaly_model=ANOMALY_MODELS[anomaly_label],
    custom_zones=parse_custom_zones(zones_text), move_thresh=float(move_thresh),
)


# --------------------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------------------
def _run_with_progress(fn, *args):
    bar = st.progress(0.0, text="Starting WTHPD? pipeline…")

    def cb(frac: float, msg: str) -> None:
        bar.progress(min(1.0, max(0.0, frac)), text=msg)

    try:
        res = fn(*args, cb=cb)
        ss.result, ss.history, ss.last_error = res, [], ""
    except Exception as exc:  # surfaced in the UI, never a stack-trace page
        ss.last_error = f"{type(exc).__name__}: {exc}"
    finally:
        bar.empty()


if demo_clicked:
    _run_with_progress(run_demo_pipeline, cfg)
    st.rerun()

if process_clicked and uploaded is not None:
    if not ultralytics_available():
        ss.last_error = ("Ultralytics is not installed — run `pip install -r requirements.txt` "
                         "(the Interactive Room Demo works without it).")
    else:
        path = save_upload(uploaded.getvalue(), uploaded.name, UPLOADS_DIR)
        _run_with_progress(run_video_pipeline, str(path), cfg)
    st.rerun()

res: Optional[PipelineResult] = ss.result
if res is not None and res.config.analysis_key() != cfg.analysis_key():
    with st.spinner("Re-running Stage 3–6 with the new settings (tracks are cached — no re-inference)…"):
        try:
            ss.result = res = reanalyze(res, cfg)
        except Exception as exc:
            ss.last_error = f"Re-analysis failed: {exc}"

engine_chip = {"auto": "🧠 AUTO · Gemini ➔ Ollama ➔ Offline", "gemini": "🧠 GEMINI REST", "ollama": "🧠 OLLAMA LOCAL",
               "offline": "🧠 SMART OFFLINE"}[mode]
header(res.source if res else None, res.run_id if res else "", engine_chip, bool(res and res.cached))
if ss.last_error:
    st.error(ss.last_error)

# --------------------------------------------------------------------------------------
# Landing page
# --------------------------------------------------------------------------------------
if res is None:
    st.markdown(
        """<div class="w-card glow"><div style="display:grid;grid-template-columns:repeat(6,1fr);gap:10px;text-align:center">
        <div><div style="font-size:1.6rem">🎞️</div><b>Ingest</b><div class="w-muted">stride-sampled CPU decode</div></div>
        <div><div style="font-size:1.6rem">🎯</div><b>Detect & Track</b><div class="w-muted">YOLO11n + ByteTrack + EMA</div></div>
        <div><div style="font-size:1.6rem">🧩</div><b>Events</b><div class="w-muted">FSM + containment reasoning</div></div>
        <div><div style="font-size:1.6rem">📊</div><b>Analytics</b><div class="w-muted">heatmaps · trajectories</div></div>
        <div><div style="font-size:1.6rem">⚠️</div><b>Anomalies</b><div class="w-muted">Isolation Forest · OC-SVM</div></div>
        <div><div style="font-size:1.6rem">🔎</div><b>Ask WTHPD?</b><div class="w-muted">EN + AR visual RAG</div></div>
        </div></div>""",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="w-card"><h4>🚀 Get started</h4><p class="w-muted">1. Click <b>🧪 Room Demo</b> in the sidebar for an '
                    'instant end-to-end run (≈3 s).<br>2. Or upload a room / desk video and press <b>🚀 Process Video</b> — a '
                    '5-minute clip runs comfortably on CPU with the Fast preset.<br>3. Ask questions in English or Arabic in '
                    '<b>🔎 Ask WTHPD?</b>.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="w-card"><h4 dir="rtl" style="text-align:right;font-family:Cairo">🚀 ابدأ من هنا</h4>'
                    + rtl("١. اضغط على زر «Room Demo» في الشريط الجانبي لتجربة النظام كاملًا فورًا. "
                          "٢. أو ارفع فيديو لغرفة أو مكتب واضغط «Process Video». "
                          "٣. اسأل الفيديو بالعربي أو بالإنجليزي في تبويب «اسأل الفيديو».") + "</div>",
                    unsafe_allow_html=True)
    st.stop()

# --------------------------------------------------------------------------------------
# Dashboard
# --------------------------------------------------------------------------------------
kpi_ribbon(res.kpis, res.meta)
st.write("")
events = res.events_df
tab1, tab2, tab3, tab4 = st.tabs([
    "🎬 Video & Event Timeline · الفيديو والتسلسل الزمني",
    "🔎 Ask WTHPD? · اسأل الفيديو",
    "📊 Spatial-Temporal Analytics · تحليل البيانات والحركة",
    "⚠️ ML Anomaly Lab & Visual Memory · كشف الشذوذ والذاكرة البصرية",
])

# ---------------------------------------------------------------- TAB 1
with tab1:
    summary_banner(res.narrative_en, res.narrative_ar)
    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        section("Processed Annotated Video", "الفيديو بعد المعالجة")
        vid = Path(res.annotated_video)
        if vid.exists() and res.video_browser_compatible:
            st.video(str(vid))
        elif vid.exists():
            st.warning("The annotated video was written without H.264 (imageio-ffmpeg missing) — use the frame inspector below.")
        st.caption(f"Writer: {res.meta.get('writer', 'n/a')} · {res.meta.get('effective_fps', 0):g} FPS · "
                   f"model: {res.meta.get('model', '')} on {res.meta.get('device', 'cpu')}")

        section("Interactive Frame / Keyframe Inspector", "مستعرض الإطارات")
        mode_insp = st.radio("Inspector mode", ["Frame slider", "Event keyframe"], horizontal=True, label_visibility="collapsed")
        if mode_insp == "Frame slider":
            frames = sorted(res.tracks_df["frame_idx"].unique().tolist()) if not res.tracks_df.empty else [0]
            fps = float(res.meta.get("fps", 25) or 25)
            if len(frames) > 1:
                pos = st.slider("Frame", 0, len(frames) - 1, 0, format="%d",
                                help="Scrub processed frames (overlays rebuilt from tracks)")
            else:
                pos = 0
            fidx = int(frames[pos])
            src = get_frame_source(res.run_id, res.source, json.dumps(res.meta, default=str))
            frame = src.get_frame(fidx)
            if frame is not None:
                zm = ZoneManager.from_dict(res.zones)
                rows = res.tracks_df[res.tracks_df["frame_idx"] == fidx]
                img = draw_annotations(frame, rows_to_detections(rows), zm.drawable,
                                       hud={"WTHPD?": "INSPECT", "": f"{fmt_ts(fidx / fps)}  F{fidx}  OBJ {len(rows)}"})
                st.image(img[:, :, ::-1], width="stretch",
                         caption=f"frame {fidx} · {fmt_ts(fidx / fps)} · {len(rows)} tracked objects")
            else:
                st.info("Frame unavailable.")
        else:
            kf_ev = events[events["keyframe_path"].astype(bool)] if not events.empty else events
            if kf_ev.empty:
                st.info("No keyframes exported.")
            else:
                opts = [f"{r.event_id} · {r.timestamp_str} · {r.event_type} · {r.primary_object}" for r in kf_ev.itertuples()]
                default = next((i for i, r in enumerate(kf_ev.itertuples()) if r.event_type == "CONTAINED"), 0)
                choice = st.selectbox("Event", opts, index=default)
                row = kf_ev.iloc[opts.index(choice)]
                st.image(row.keyframe_path, width="stretch", caption=row.description_en)
                st.markdown(rtl(row.description_ar), unsafe_allow_html=True)

    with right:
        section("Event Timeline", "التسلسل الزمني للأحداث")
        if events.empty:
            st.info("No events were extracted. Try lowering the detection confidence or using the Detailed preset.")
        else:
            types = sorted(events["event_type"].unique().tolist())
            default_types = [t for t in types if t != "DETECTED"] or types
            sel = st.multiselect("Event types", types, default=default_types, label_visibility="collapsed",
                                 format_func=lambda t: f"{t} · {EVENT_AR.get(t, '')}")
            show_kf = st.toggle("Inline keyframe previews", value=True)
            shown = events[events["event_type"].isin(sel)]
            with st.container(height=760):
                for i, ev in enumerate(shown.head(250).to_dict("records")):
                    st.markdown(event_card(ev), unsafe_allow_html=True)
                    if show_kf and ev.get("keyframe_path"):
                        with st.expander(f"🖼 {ev['event_id']} evidence keyframe"):
                            st.image(ev["keyframe_path"], width="stretch")
                if len(shown) > 250:
                    st.caption(f"Showing 250 of {len(shown)} events — use the Analytics table for the full list.")

# ---------------------------------------------------------------- TAB 2
with tab2:
    section("Ask WTHPD? — Ask The Video", "اسأل الفيديو بالعربي أو بالإنجليزي")
    with st.form("ask_form", clear_on_submit=True):
        q_col, b_col = st.columns([5, 1])
        typed = q_col.text_input("Question", placeholder="Where was the laptop last seen?  ·  اللابتوب اتشاف فين آخر مرة؟",
                                 label_visibility="collapsed")
        submitted = b_col.form_submit_button("⚡ Ask", type="primary", width="stretch")
    st.markdown('<div class="w-muted">Quick questions · أسئلة سريعة</div>', unsafe_allow_html=True)
    for lang_i, chips_row in enumerate((
        [(f"qe{i}", q[0]) for i, q in enumerate(QUICK_QUESTIONS)],
        [(f"qa{i}", q[1]) for i, q in enumerate(QUICK_QUESTIONS)],
    )):
        try:
            row = st.container(horizontal=True, gap="small", horizontal_alignment="right" if lang_i else "left")
        except TypeError:  # older Streamlit without horizontal containers
            row = st.container()
        with row:
            for key, label in chips_row:
                if st.button(label, key=key):
                    ss.pending_q = label
    question = typed.strip() if submitted and typed.strip() else ss.pending_q
    ss.pending_q = None
    if question:
        with st.spinner("WTHPD? is reasoning over the visual memory…"):
            try:
                ans = query_engine(res).ask(question, mode=mode, gemini_key=gemini_key, ollama_url=ollama_url,
                                            ollama_model=ollama_model, attach_image=attach_image)
                ss.history.insert(0, ans)
            except Exception as exc:  # the engine has its own fallbacks; this is a last-resort guard
                st.error(f"Query failed: {exc}")
    if ss.history:
        st.write("")
        response_matrix(ss.history[0])
        if len(ss.history) > 1:
            st.write("")
            section("Conversation history", "سجل المحادثة")
            for h in ss.history[1:12]:
                st.markdown(history_item(h), unsafe_allow_html=True)
    else:
        st.info("Ask a question or click a quick-question chip. Answers come with Timestamp · Location · Confidence and the "
                "annotated evidence frame.")

# ---------------------------------------------------------------- TAB 3
with tab3:
    an = res.analytics
    W, H = int(res.meta["width"]), int(res.meta["height"])
    c1, c2 = st.columns(2)
    with c1:
        overlay = cached_heatmap(str(res.run_dir), res.config.analysis_key(), res)
        st.plotly_chart(charts.heatmap_figure(overlay), width="stretch", config={"displaylogo": False})
    with c2:
        st.plotly_chart(charts.trajectory_map(an.trajectories(), res.background_path, W, H), width="stretch",
                        config={"displaylogo": False})
    st.plotly_chart(charts.activity_over_time(res.activity_df), width="stretch", config={"displaylogo": False})
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(charts.distance_by_object(res.summary_df), width="stretch", config={"displaylogo": False})
    with c4:
        st.plotly_chart(charts.event_type_distribution(events), width="stretch", config={"displaylogo": False})
    labels, counts, durs = an.interaction_matrix()
    st.plotly_chart(charts.interaction_matrix(labels, counts, durs), width="stretch", config={"displaylogo": False})

    section("Object Summary", "ملخص العناصر")
    st.dataframe(res.summary_df, width="stretch", hide_index=True)

    section("Structured Event Data", "جدول الأحداث")
    f1, f2, f3 = st.columns([2, 2, 1])
    t_sel = f1.multiselect("Event type", sorted(events["event_type"].unique()) if not events.empty else [])
    o_sel = f2.multiselect("Object", sorted(events["primary_object"].unique()) if not events.empty else [])
    only_anom = f3.toggle("Anomalies only")
    tbl = events.copy()
    if t_sel:
        tbl = tbl[tbl["event_type"].isin(t_sel)]
    if o_sel:
        tbl = tbl[tbl["primary_object"].isin(o_sel) | tbl["secondary_object"].isin(o_sel)]
    if only_anom:
        tbl = tbl[tbl["is_anomaly"]]
    st.dataframe(tbl.drop(columns=["keyframe_path"]), width="stretch", hide_index=True,
                 column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f"),
                                "anomaly_score": st.column_config.NumberColumn("anomaly %", format="%.0f")})
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ Export Events CSV", events.to_csv(index=False).encode("utf-8-sig"), f"wthpd_events_{res.run_id}.csv",
                       "text/csv", width="stretch")
    d2.download_button("⬇️ Export Tracks CSV", res.tracks_df.to_csv(index=False).encode("utf-8"), f"wthpd_tracks_{res.run_id}.csv",
                       "text/csv", width="stretch")
    d3.download_button("⬇️ Export JSON Report", json.dumps(res.report(), ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                       f"wthpd_report_{res.run_id}.json", "application/json", width="stretch")

# ---------------------------------------------------------------- TAB 4
with tab4:
    info = res.anomaly_info or {}
    for col, card in zip(st.columns(4), [
        kpi_card("Anomaly Model", "نموذج الشذوذ", info.get("model", "—"), "unsupervised · StandardScaler"),
        kpi_card("Windows", "النوافذ الزمنية", str(info.get("n_windows", 0)), "3.0 s window · 1.5 s step"),
        kpi_card("Flagged Windows", "نوافذ مرصودة", str(info.get("n_flagged", 0)),
                 f"threshold {float(info.get('threshold', 55)):.0f}%", alert=info.get("n_flagged", 0) > 0),
        kpi_card("Scoring Mode", "طريقة التقييم", str(info.get("mode", "—")).split(":")[0], str(info.get("mode", ""))),
    ]):
        col.markdown(card, unsafe_allow_html=True)
    st.plotly_chart(charts.anomaly_timeline(res.windows_df, float(info.get("threshold", 55)), events, info.get("model", "")),
                    width="stretch", config={"displaylogo": False})

    section("⚠️ Unusual Events Gallery", "معرض الأحداث غير المعتادة")
    un = events[events["event_type"] == "UNUSUAL_EVENT"] if not events.empty else events
    if un.empty:
        st.success("No unusual events flagged — behaviour matches the learned baseline. · لا توجد أحداث غير معتادة.")
    else:
        for ev in un.to_dict("records"):
            with st.container(border=True):
                g1, g2, g3 = st.columns([1.1, 1.2, 1])
                with g1:
                    if ev.get("keyframe_path"):
                        st.image(ev["keyframe_path"], width="stretch")
                with g2:
                    st.markdown(event_card(ev), unsafe_allow_html=True)
                with g3:
                    w = res.windows_df
                    cand = w[(w["t_start"] <= ev["timestamp_sec"]) & (w["t_end"] > ev["timestamp_sec"])]
                    if cand.empty:
                        cand = w.iloc[[int((w["t_start"] - ev["timestamp_sec"]).abs().idxmin())]]
                    peak = cand.loc[cand["anomaly_score"].idxmax()]
                    st.plotly_chart(charts.feature_spikes(peak), width="stretch", config={"displaylogo": False},
                                    key=f"spk_{ev['event_id']}")

    section("🧠 Visual Memory Inspector", "مستعرض الذاكرة البصرية")
    mem = get_memory(str(res.run_dir), res.config.analysis_key(), res)
    insp = mem.inspect()
    for col, card in zip(st.columns(3), [
        kpi_card("Vector Backend", "مخزن المتجهات", "Chroma" if "chroma" in insp["backend"] else "Hybrid", insp["backend"]),
        kpi_card("Indexed Memories", "الذكريات المفهرسة", str(insp.get("vector_count", 0)), "bilingual event documents"),
        kpi_card("SQLite Tables", "جداول SQLite", str(len(insp.get("tables", {}))), "run_memory.sqlite"),
    ]):
        col.markdown(card, unsafe_allow_html=True)
    if insp.get("chroma_error"):
        st.caption(f"ChromaDB note: {insp['chroma_error']} — the multilingual hybrid retriever is serving all searches.")
    s1, s2 = st.columns([1, 1.4])
    with s1:
        st.markdown("**SQLite** · `run_memory.sqlite`")
        st.dataframe(pd.DataFrame([{"table": k, "rows": v} for k, v in insp.get("tables", {}).items()]), hide_index=True,
                     width="stretch")
        table = st.selectbox("Preview table", list(insp.get("tables", {}).keys()) or ["events"])
        try:
            st.dataframe(mem.sql(f'SELECT * FROM "{table}" LIMIT 50'), width="stretch", hide_index=True, height=240)
        except Exception as exc:
            st.caption(f"SQLite preview unavailable: {exc}")
    with s2:
        st.markdown("**Vector store sample** (bilingual documents)")
        st.dataframe(pd.DataFrame(insp.get("vector_sample", [])), width="stretch", hide_index=True, height=230)
        probe = st.text_input("Semantic search playground (EN / AR)", value="laptop backpack الحقيبة")
        if probe.strip():
            hits = mem.search(probe, k=6)
            st.caption(f"{len(hits)} hits in {mem.last_latency_ms:.1f} ms via {mem.backend}")
            st.dataframe(pd.DataFrame([{k: h.get(k) for k in ("rank", "event_id", "timestamp_str", "event_type", "primary_object",
                                                                "score", "hybrid_score", "chroma_score")} for h in hits]),
                         width="stretch", hide_index=True)

st.markdown(
    f'<div class="w-muted" style="text-align:center;margin-top:24px">WTHPD? · run <code>{esc(res.run_id)}</code> · '
    f'artifacts in <code>{esc(res.run_dir)}</code> · timings {esc(json.dumps(res.timings))}</div>',
    unsafe_allow_html=True,
)
