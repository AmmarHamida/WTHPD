# WTHPD? — What Happened?
### AI That Understands What Happened · ذكاء اصطناعي يفهم اللي حصل في الفيديو

WTHPD? turns a raw video into **spatial-temporal intelligence** on a CPU-only laptop:

```
Raw Video ➔ YOLO11n + ByteTrack ➔ Semantic Events (FSM + containment reasoning)
          ➔ Structured Analytics ➔ Unsupervised ML Anomalies ➔ Visual Memory ➔ "Ask WTHPD?" (EN + AR)
```

Ask *"Where was the laptop last seen?"* or *"اللابتوب اتشاف فين آخر مرة؟"* and get
**Answer + Timestamp + Location + Confidence + the annotated evidence frame**.

---

## ⚡ Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# Linux only (optional, much smaller CPU-only PyTorch):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env                                     # optional: GEMINI_API_KEY / Ollama
streamlit run app.py
```

1. Click **🧪 Load Interactive Room Demo (Instant)** in the sidebar. A 60-second desk scenario runs through
   every engine in about 3 seconds.
2. Or upload an `.mp4 / .avi / .mov / .mkv` and press **🚀 Process Video**.
3. Open **🔎 Ask WTHPD?** and click a quick-question chip or type in English or Arabic.

Verify the installation:

```bash
python scripts/smoke_test.py            # demo, events, both anomaly models, EN/AR QA, app compile, AppTest
python scripts/smoke_test.py --yolo     # + real YOLO11n/ByteTrack path and the artifact cache
python scripts/smoke_test.py --video my_room.mp4
```

---

## 🧱 Architecture

```text
wthpd/
├── app.py                    Streamlit dashboard (sidebar control center, KPI ribbon, 4 tabs)
├── config/settings.py        thresholds, COCO mappings, presets, palette, bilingual labels
├── core/
│   ├── video_processor.py    probing, content-hash run ids, stride generator, H.264 writer, frame sources
│   ├── tracker.py            YOLO+ByteTrack CPU wrapper, EMA smoothing, velocity, futuristic overlays
│   ├── zones.py              auto Desk Zone (dining table + 10 % padding), custom ROI zones, fallback regions
│   ├── event_engine.py       spatial-temporal FSM, cooldown debouncing, containment heuristic, keyframes
│   ├── analytics.py          object summary, activity series, heatmap, trajectories, interaction matrix, narrative
│   ├── anomaly_detector.py   sliding windows → 9 features → Isolation Forest / One-Class SVM (+ z-score rules)
│   ├── visual_memory.py      SQLite store + ChromaDB + Multilingual hybrid TF-IDF retriever
│   ├── query_engine.py       hybrid agentic RAG: fact extractor + Gemini REST + Ollama REST + offline engine
│   ├── demo_simulator.py     realistic 60 s room scenario (noisy simulated tracks + rendered frames)
│   └── pipeline.py           orchestrator + two-level artifact cache (the one addition to the spec tree)
├── ui/  theme.py · components.py · charts.py
├── scripts/smoke_test.py
└── data/runs/<run_id>/       tracks.csv, events.csv, keyframes/, annotated.mp4, run_memory.sqlite, chroma/
```

### Stage by stage

| Stage | What happens | Key details |
|---|---|---|
| 1 · Ingest | `probe_video`, `iter_frames(stride)` | `stride = max(1, round(native_fps / target_fps))`; skipped frames are only `grab()`-ed |
| 2 · Track | `model.track(persist=True, tracker="bytetrack.yaml", device="cpu")` | `yolo11n.pt` → `yolov8n.pt` fallback; CUDA only if usable; EMA α = 0.4 on normalized centroids; labels such as `laptop#2` |
| 3 · Events | `EventEngine` | `DETECTED` ≥ 0.6 s · `INTERACTION` ≥ 0.8 s · `MOVED` > 0.045 in 1 s · `ZONE_CHANGED` · `CONTAINED` · `TAKEN_BY_PERSON` · `DISAPPEARED` / `PERSON_EXITED` ≥ 2 s; per-pair cooldowns; ByteTrack ID-switch stitching |
| 4 · Analytics | `AnalyticsEngine` | summary table, 5 s activity bins, motion-weighted Gaussian heatmap, trajectories, interaction matrix, bilingual narrative |
| 5 · Anomalies | `AnomalyDetector` | 3.0 s windows / 1.5 s step; features `[mean_velocity, max_velocity, portable_obj_displacement, active_objects, event_count, interaction_count, containment_count, disappearance_count, zone_leave_count]`; `StandardScaler`; IF or OC-SVM blended with a z-score rule score; short clips (< 5 windows) use model + z-score |
| 6 · Memory + QA | `VisualMemory`, `QueryEngine` | SQLite + Chroma (offline hashing embedder) + char/word TF-IDF hybrid (< 20 ms); deterministic fact extractor first, then the LLM writes strict JSON |

### 🎒 Containment reasoning (the signature feature)
A camera cannot see inside a closed bag. When a portable object (`laptop, phone, book, bottle, cup, mouse,
keyboard`) is missing for ≥ 1.2 s, WTHPD? inspects its last 1.5 s:

* it must have **recently moved or been handled by a person**;
* its last boxes must overlap (`IoU > 0.03`) or sit within `0.15` (normalized edge distance) of a visible
  `backpack / handbag / suitcase` → **`CONTAINED` inside `<container>`**;
* otherwise, tight proximity to a person → **`TAKEN_BY_PERSON`** (pocketed or carried);
* otherwise, after 2 s → **`DISAPPEARED`**.

The object's **last known state** becomes `Inside backpack#3`, and the last clear frame before it vanished
is saved with both the object and the container highlighted.

### 🧠 Ask WTHPD? engines
| Mode | Behaviour |
|---|---|
| **Auto** | Gemini (if key) ➔ Ollama (if reachable) ➔ Smart Offline |
| **Google Gemini API** | `POST …/models/gemini-2.5-flash:generateContent` over `requests`, with the evidence keyframe attached as `inline_data` |
| **Local Ollama** | `GET /api/tags` (model dropdown) and `POST /api/chat` with `format: json` |
| **Offline Deterministic** | bilingual intent parser + pandas fact extractor + hybrid retriever, answers every built-in question |

LLM output is validated against the schema, the reply language and an existing event id. Anything invalid
falls back to the deterministic answer, so a question never crashes or comes back empty.

### ⚡ Caching
`run_id = SHA-256(video head/tail bytes + file size + inference config)`. Switching tabs, asking
questions, or changing the anomaly model, zones or move threshold **never re-runs YOLO**. Only Stages 3–6
(about 1 s) are recomputed from the cached `tracks.csv`.

### 🎛 CPU presets
| Preset | Sampling | YOLO imgsz |
|---|---|---|
| Fast | 4 FPS | 480 |
| Balanced | 6 FPS | 640 |
| Detailed | 10 FPS | 640 |

On a 2-core cloud CPU, a 50 s 768×432 clip ran Stage 1–6 in about 18 s with the Fast preset (about 14 processed fps).

### 🧪 Interactive Room Demo
The demo does **not** run YOLO on drawings, because synthetic shapes are not COCO objects. It produces noisy,
ByteTrack-like detections (bbox jitter, confidence noise, 2.5 % dropouts, one ghost detection), passes them
through the real `TrackStateManager` (EMA, velocity, zones), and then through Stages 3–6. The storyline:
the person enters, works on the laptop, slides the phone, carries the laptop into the backpack (00:47),
pockets the phone (00:52) and leaves (00:56).

---

## 🇸🇦 الدليل بالعربي

**WTHPD? (إيه اللي حصل؟)** نظام بيحوّل أي فيديو لفهم مكاني وزمني كامل، ويشتغل على لابتوب من غير كارت شاشة:

1. **رصد وتتبع العناصر** باستخدام YOLO11n و ByteTrack على المعالج (CPU)، مع تنعيم الحركة (EMA) عشان اهتزاز الصندوق ميتحسبش حركة.
2. **استخراج الأحداث**: رصد العنصر، التفاعل، الحركة، الانتقال بين المناطق، **وضع العنصر داخل الحقيبة**، أخذ الشخص للعنصر، الاختفاء، ومغادرة الشخص.
3. **منطق الاحتواء**: لو اللابتوب اختفى وكان بيتحرك أو الشخص ماسكه، وآخر مكان ليه كان لازق في الشنطة، النظام يستنتج إنه **اتحط جوه الشنطة** ويحفظ آخر صورة واضحة كدليل.
4. **التحليلات**: خريطة حرارية للنشاط، مسارات الحركة، مصفوفة التفاعل، وملخص تنفيذي بالعربي والإنجليزي.
5. **كشف الأحداث غير الطبيعية** بنموذجي Isolation Forest و One-Class SVM على نوافذ زمنية مدتها 3 ثواني.
6. **اسأل الفيديو**: اكتب سؤالك بالعربي أو بالإنجليزي، والرد بيكون بنفس لغة السؤال ومعاه **التوقيت (Timestamp) والمكان (Location) ونسبة الثقة (Confidence) وصورة الدليل**.

### التشغيل
```bash
pip install -r requirements.txt
streamlit run app.py
```
اضغط **«Load Interactive Room Demo»** عشان تجرب كل حاجة فورًا، أو ارفع فيديو واضغط **«Process Video»**.

### أمثلة أسئلة
- اللابتوب اتشاف فين آخر مرة؟
- إيه اللي حصل للموبايل؟
- إمتى اللابتوب اتحرك؟
- إيه اللي اتغير خلال الفيديو؟
- إيه اللي حصل بعد ما الشخص مشي؟
- إيه الأحداث غير الطبيعية اللي حصلت؟
- إيه أكتر عنصر اتحرك في الفيديو؟

### محركات الإجابة
- **Gemini**: حط `GEMINI_API_KEY` في ملف `.env` أو في الشريط الجانبي.
- **Ollama**: شغّل `ollama serve` واختار الموديل من القائمة.
- **بدون إنترنت**: المحرك الذكي الداخلي بيجاوب على كل الأسئلة من البيانات مباشرةً.

---

## 🔧 Troubleshooting
* **`chromadb` fails to install on Windows**: remove it from `requirements.txt`. The SQLite + scikit-learn
  multilingual hybrid store takes over automatically.
* **The video does not play in the browser**: `imageio-ffmpeg` is missing, so OpenCV wrote `mp4v`. Use the
  frame-slider inspector, or reinstall `imageio-ffmpeg`.
* **No detections**: lower the confidence slider, switch to the *Detailed* preset, or enable *Track all 80
  COCO classes*.
* **First run is slow**: Ultralytics downloads `yolo11n.pt` (about 5 MB) once.

## Limitations
* Containment is an inference from occlusion and proximity, not an X-ray. A laptop occluded by a person
  next to a bag can look the same as one going into the bag. The confidence score reflects this.
* ByteTrack IDs can switch after long occlusions. The stitcher merges same-class fragments that restart
  within 2.5 s and 0.08 normalized distance, but crowded scenes can still fragment.
