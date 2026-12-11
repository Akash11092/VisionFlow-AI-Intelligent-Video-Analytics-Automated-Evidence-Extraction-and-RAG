# VisionFlow AI
Watch less. Discover more.

**Problem:** reviewing CCTV by hand is slow. **Input:** an MP4. **Output:** movement events, objects, evidence photos, heatmap, highlights, CSV/JSON.

**Core idea:** a cheap MOG2 motion gate runs YOLO on moving frames, plus once per second when idle. The saving depends on how busy the video is.

## Run on Windows
1. Install Python 3.11 (python.org). FFmpeg comes with `imageio-ffmpeg`.
2. Double-click `run.bat`. The first run needs internet for packages and `yolo11n.pt`.
3. Tests: `.venv\Scripts\activate` then `python -m pytest -s`

Hardware: an EliteBook 840 G5 (8th-gen i5/i7) should handle YOLO nano on CPU. 8 GB RAM minimum, 16 GB preferred for a local LLM later. Speed has not been measured on that laptop.

## Architecture
Upload → motion gate → YOLO nano + ByteTrack → event grouping → evidence, heatmap, highlights → Streamlit

Planned: → SQLite + ChromaDB → RAG, local LLM and rules → FastAPI

| Technology | Why |
|---|---|
| OpenCV | Cheap motion detection |
| YOLO11n, PyTorch, ByteTrack | Light detection and tracking on CPU |
| Streamlit, Plotly | Dashboard in Python |

Structure: `backend/engine.py` (pipeline), `frontend/app.py` (UI), `tests/`, `data/` (local runs; delete a folder to delete a video).

## Roadmap and status
- [x] Phase 1: upload, motion, detection, timestamps, evidence, highlights, dashboard
- [x] Early Phase 2: adaptive inference, tracking IDs, heatmap
- [ ] Phase 2: region of interest, segmentation, OCR, duplicate filtering across events
- [x] Phase 3 (part): Isolation Forest, synthetic tuning experiment (`python -m ml.train_anomaly`)
- [ ] Phase 3 (rest): event classifier, TensorFlow experiment, real labelled evaluation
- [x] Phase 4 (part): SQLite, ChromaDB retrieval, grounded Ollama answers with fallback
- [x] Monitoring rules with selected area (count and duration, person or vehicle)
- [ ] Phase 4 (rest): stationary and time-of-day rules, LLM reports, LangChain, retrieval evaluation
- [x] Phase 5 (part): FastAPI, PDF reports, delete endpoint, end-to-end test
- [ ] Phase 5 (rest): Docker, delete button in UI, measured benchmarks

## Limitations
- YOLO nano misses small or dark objects and only knows its pretrained classes.
- Skipped idle frames can change tracking IDs; stationary objects stop counting as motion.
- Movement already present in the first frames can be missed.
- Direction and location are rough, from the largest moving region.
- Footage reduction is not the same as end-to-end time saved.
- Ultralytics is AGPL-3.0; check this before commercial use.

## Search setup
Install Ollama from ollama.com, then run `ollama pull llama3.2:1b`. Without it, search lists matching events.
The first search downloads the `all-MiniLM-L6-v2` embedding model. Time filters use seconds within each video.
Checking cited event IDs does not prove the LLM's wording is correct.

## API
`python -m uvicorn backend.main:app` then open http://127.0.0.1:8000/docs. The dashboard works without it.

## Full check
`python scripts/e2e_check.py` (or add your video path) runs upload, real YOLO, search and PDF.
