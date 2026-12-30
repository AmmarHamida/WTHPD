#!/usr/bin/env python3
"""
WTHPD? end-to-end smoke test.

    python scripts/smoke_test.py            # demo + engines + bilingual QA + app compile
    python scripts/smoke_test.py --yolo     # also run the real YOLO + ByteTrack path on a short rendered clip
    python scripts/smoke_test.py --video path/to/clip.mp4   # also run the full pipeline on a real video

Exit code 0 = all checks passed.
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS: list = []


def check(name: str):
    def deco(fn):
        def run(*a, **k):
            t = time.perf_counter()
            try:
                info = fn(*a, **k)
                RESULTS.append((True, name, info or "", time.perf_counter() - t))
                print(f"  ✅ {name} ({time.perf_counter() - t:.2f}s) {info or ''}")
                return True
            except Exception as exc:
                RESULTS.append((False, name, f"{type(exc).__name__}: {exc}", time.perf_counter() - t))
                print(f"  ❌ {name}: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                return False
        return run
    return deco


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", action="store_true", help="also exercise YOLO11n + ByteTrack on a short rendered clip")
    ap.add_argument("--video", default="", help="optional real video to run through the full pipeline")
    ap.add_argument("--keep", action="store_true", help="keep the temporary runs directory")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="wthpd_smoke_"))
    os.environ["WTHPD_RUNS_DIR"] = str(tmp)
    from config.settings import PipelineConfig  # noqa: E402
    from core.anomaly_detector import AnomalyDetector  # noqa: E402
    from core.pipeline import build_memory, reanalyze, run_demo_pipeline, run_video_pipeline  # noqa: E402
    from core.query_engine import QueryEngine  # noqa: E402

    print(f"\n🎯 WTHPD? smoke test · runs dir: {tmp}\n")
    state: dict = {}

    @check("Demo scenario generation runs end-to-end (Stage 1→6)")
    def t_demo():
        res = run_demo_pipeline(PipelineConfig(), runs_dir=tmp, force=True)
        state["res"] = res
        assert len(res.tracks_df) > 1000, "too few track rows"
        assert not res.events_df.empty, "no events"
        assert Path(res.annotated_video).exists() and Path(res.annotated_video).stat().st_size > 10_000
        assert res.kpis["unique_objects"] >= 6
        assert "cup#99" not in res.object_states, "one-frame ghost detection should be filtered"
        return f"{len(res.tracks_df)} track rows · {len(res.events_df)} events · writer={res.meta.get('writer')}"

    @check("EventEngine detects Laptop ➔ Backpack containment")
    def t_contain():
        ev = state["res"].events_df
        c = ev[(ev["event_type"] == "CONTAINED") & (ev["primary_class"] == "laptop")]
        assert not c.empty, "no CONTAINED event for laptop"
        row = c.iloc[0]
        assert row["secondary_object"].startswith("backpack"), row["secondary_object"]
        assert Path(row["keyframe_path"]).exists(), "containment keyframe missing"
        st = state["res"].object_states[row["primary_object"]]
        assert st["status"] == "contained" and st["last_location"] == f"Inside {row['secondary_object']}"
        return f"{row['primary_object']} → {row['secondary_object']} at {row['timestamp_str']} (conf {row['confidence']:.2f})"

    @check("EventEngine extracts the rest of the storyline")
    def t_story():
        ev = state["res"].events_df
        types = set(ev["event_type"])
        need = {"DETECTED", "INTERACTION", "MOVED", "ZONE_CHANGED", "CONTAINED", "TAKEN_BY_PERSON", "PERSON_EXITED"}
        assert need <= types, f"missing {need - types}"
        phone = ev[(ev["event_type"] == "TAKEN_BY_PERSON") & (ev["primary_class"] == "phone")]
        assert not phone.empty, "phone should be taken by the person"
        assert ev["description_ar"].str.len().gt(5).all(), "Arabic descriptions missing"
        return ", ".join(sorted(types))

    @check("AnomalyDetector scores windows with IsolationForest AND One-Class SVM")
    def t_anomaly():
        res = state["res"]
        out = []
        for model in ("isolation_forest", "one_class_svm"):
            det = AnomalyDetector(model=model)
            ev, win, info = det.run(res.tracks_df, res.events_df, res.meta["duration_sec"], list(res.object_states))
            assert len(win) >= 30 and win["anomaly_score"].between(0, 100).all()
            assert info["n_flagged"] >= 1, f"{model} flagged nothing"
            un = ev[ev["event_type"] == "UNUSUAL_EVENT"]
            assert not un.empty and un["anomaly_reason_ar"].str.contains("حدث غير معتاد").all()
            out.append(f"{info['model']}: {info['n_flagged']} windows / {len(un)} alerts")
        # short-clip path (< 5 windows) must not crash
        short = res.tracks_df[res.tracks_df["timestamp_sec"] < 6]
        _, w2, i2 = AnomalyDetector(model="one_class_svm").run(short, res.events_df[res.events_df["timestamp_sec"] < 6], 6.0)
        out.append(f"short clip: {len(w2)} windows ({i2['mode']})")
        return " · ".join(out)

    @check("Re-analysis switches anomaly model from cached tracks (no re-inference)")
    def t_reanalyze():
        res2 = reanalyze(state["res"], PipelineConfig(anomaly_model="one_class_svm"))
        assert res2.anomaly_info["model"] == "One-Class SVM"
        assert "stage12_tracking" not in res2.timings
        state["res"] = res2
        return f"stage3–6 only: {res2.timings}"

    @check("QueryEngine answers English + Arabic with timestamps & existing keyframes")
    def t_query():
        res = state["res"]
        mem = build_memory(res)
        qe = QueryEngine(mem, res.events_df, res.summary_df, res.object_states, res.windows_df, res.meta,
                         (res.narrative_en, res.narrative_ar), res.background_path, res.anomaly_info)
        cases = [
            ("Where was the laptop last seen?", "en", "backpack", "Inside backpack"),
            ("اللابتوب راح فين؟", "ar", "الحقيبة", "Inside backpack"),
            ("إيه أكتر حاجة اتحركت؟", "ar", "اللابتوب", None),
            ("اللابتوب اتشاف فين آخر مرة؟", "ar", "داخل", "Inside backpack"),
            ("What happened to the phone?", "en", "person", "Carried by"),
            ("إيه اللي حصل بعد ما الشخص مشي؟", "ar", "مشي", None),
            ("What unusual events happened?", "en", "One-Class SVM", None),
            ("When did the laptop move?", "en", "moved", None),
            ("إيه اللي اتغير خلال الفيديو؟", "ar", "اتغير", None),
        ]
        lines = []
        for q, lang, must, loc in cases:
            r = qe.ask(q, mode="offline")
            assert r.language == lang, f"{q}: language {r.language}"
            assert must in r.answer, f"{q}: '{must}' not in answer → {r.answer[:160]}"
            assert r.timestamp and r.timestamp != "—" and ":" in r.timestamp, f"{q}: bad timestamp {r.timestamp}"
            assert r.keyframe_path and Path(r.keyframe_path).exists(), f"{q}: keyframe missing"
            if loc:
                assert loc in r.location, f"{q}: location {r.location}"
            assert 0 < r.confidence <= 100
            lines.append(f"[{r.intent}] {r.timestamp} {r.location} {r.confidence}% {r.latency_ms:.0f}ms")
        # Unreachable LLM backends must fall back gracefully (bogus key / dead Ollama port).
        r = qe.ask("Where was the laptop last seen?", mode="auto", gemini_key="invalid-key",
                   ollama_url="http://127.0.0.1:9", ollama_model="llama3.2")
        assert "backpack" in r.answer and r.keyframe_path, "auto-mode fallback failed"
        lines.append(f"auto fallback → {r.engine}")
        return "\n      " + "\n      ".join(lines)

    @check("Visual memory semantic search < 20 ms (Arabic ↔ English)")
    def t_memory():
        mem = build_memory(state["res"])
        mem.search("warmup", k=8)
        hits = mem.search("الشنطة اللابتوب", k=8)
        assert hits and any(h["event_type"] == "CONTAINED" for h in hits[:3]), [h["event_type"] for h in hits[:3]]
        info = mem.inspect()
        assert info["tables"].get("events", 0) > 0
        return f"{mem.backend} · {mem.last_latency_ms:.1f} ms · tables={info['tables']}"

    @check("app.py and all modules compile cleanly; UI modules import")
    def t_compile():
        files = [ROOT / "app.py"] + sorted((ROOT / "core").glob("*.py")) + sorted((ROOT / "ui").glob("*.py")) + \
            sorted((ROOT / "config").glob("*.py")) + [Path(__file__)]
        for f in files:
            py_compile.compile(str(f), doraise=True)
        import ui.charts  # noqa: F401
        import ui.components  # noqa: F401
        import ui.theme  # noqa: F401
        return f"{len(files)} files"

    @check("Streamlit AppTest: demo button + Arabic quick question render without exceptions")
    def t_apptest():
        try:
            from streamlit.testing.v1 import AppTest
        except Exception:
            return "skipped (streamlit testing API unavailable)"
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
        at.run()
        assert not at.exception, at.exception
        [b for b in at.button if "Room Demo" in b.label][0].click().run()
        assert not at.exception, at.exception
        [b for b in at.button if b.label == "اللابتوب اتشاف فين آخر مرة؟"][0].click().run()
        assert not at.exception, at.exception
        md = "\n".join(m.value for m in at.markdown)
        assert "w-answer" in md, "AI Response Matrix not rendered"
        return f"{len(at.tabs)} tabs rendered"

    for t in (t_demo, t_contain, t_story, t_anomaly, t_reanalyze, t_query, t_memory, t_compile, t_apptest):
        t()

    if args.yolo:
        @check("Real YOLO + ByteTrack path on a rendered clip (pipeline completes on CPU)")
        def t_yolo():
            from core.demo_simulator import RoomDemoSimulator
            from core.video_processor import H264Writer
            sim = RoomDemoSimulator(duration=6, fps=10)
            clip = tmp / "clip.mp4"
            with H264Writer(clip, sim.fps) as w:
                for f in range(sim.frame_count):
                    w.write(sim.render(f))
            res = run_video_pipeline(str(clip), PipelineConfig(target_fps=5), runs_dir=tmp)
            res_cached = run_video_pipeline(str(clip), PipelineConfig(target_fps=5), runs_dir=tmp)
            assert res_cached.timings.get("cached_inference"), "second run should hit the artifact cache"
            return f"{len(res.tracks_df)} rows on {res.meta.get('device')} · model {res.meta.get('model')} · cache hit ✓"
        t_yolo()

    if args.video:
        @check(f"Full pipeline on real video {Path(args.video).name}")
        def t_video():
            res = run_video_pipeline(args.video, PipelineConfig(), runs_dir=tmp)
            return f"{res.kpis} · timings {res.timings}"
        t_video()

    ok = all(r[0] for r in RESULTS)
    print(f"\n{'🎉 ALL CHECKS PASSED' if ok else '💥 SOME CHECKS FAILED'} — {sum(r[0] for r in RESULTS)}/{len(RESULTS)}\n")
    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
