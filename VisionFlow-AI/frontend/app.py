import sys, uuid
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from backend.engine import analyze, yolo_detector

st.set_page_config(page_title="VisionFlow AI", layout="wide")
st.title("VisionFlow AI")
st.caption("Watch less. Discover more. Video stays on this computer.")
with st.sidebar:
    conf = st.slider("Detection confidence", 0.1, 0.9, 0.35)
    area = st.slider("Minimum movement area (% of frame)", 0.1, 5.0, 0.3)
    pad = st.slider("Highlight context (seconds)", 0.0, 3.0, 1.0)
    compare = st.checkbox("Also run baseline (every frame, slower)")
file = st.file_uploader("Upload an MP4", type=["mp4"])
if file and st.button("Analyze video", type="primary"):
    run = ROOT / "data" / uuid.uuid4().hex
    run.mkdir(parents=True)
    video = run / "input.mp4"
    video.write_bytes(file.getbuffer())
    bar = st.progress(0.0, "Analyzing")
    try:
        args = dict(min_area=area / 100, padding=pad, progress=bar.progress)
        result = analyze(video, run, yolo_detector(conf=conf), **args)
        base = analyze(video, run / "baseline", yolo_detector(conf=conf), adaptive=False, **args) if compare else None
        bar.progress(1.0, "Done")
        st.session_state.run = (run, result, base)
    except Exception as e:
        st.error(f"Analysis failed: {e}")

if "run" in st.session_state:
    run, result, base = st.session_state.run
    s, events = result["summary"], result["events"]
    for col, (name, value) in zip(st.columns(5), [
            ("Events", s["events"]), ("Movement (s)", s["movement"]), ("Processing (s)", s["processing_seconds"]),
            ("Footage reduction", f'{s["review_reduction_pct"]}%'), ("Fewer YOLO calls", f'{s["inference_reduction_pct"]}%')]):
        col.metric(name, value)
    if s["camera_motion_frames"]:
        st.warning("Large whole-frame changes were ignored (camera movement or lighting).")
    st.video(str(run / "input.mp4"))
    if not events:
        st.info("No significant movement found. Try a lower minimum movement area.")
    else:
        fig = go.Figure(go.Bar(orientation="h", base=[e["start"] for e in events],
                               x=[e["end"] - e["start"] for e in events],
                               y=[f'Event {e["event_id"]}' for e in events],
                               hovertext=[e["description"] for e in events]))
        fig.update_layout(xaxis_title="Seconds", xaxis_range=[0, s["duration"]], yaxis_autorange="reversed")
        st.plotly_chart(fig)
        table = pd.DataFrame(events).drop(columns=["evidence", "evidence_annotated"])
        st.dataframe(table, hide_index=True)
        st.subheader("Highlights")
        st.video(str(run / "highlights.mp4"))
        st.subheader("Evidence")
        for col, e in zip(st.columns(3) * len(events), events):
            col.image(e["evidence_annotated"], caption=f'Event {e["event_id"]} at {e["start"]}s: {e["description"]}')
        st.download_button("Download CSV", table.to_csv(index=False), "events.csv")
        st.download_button("Download highlights", (run / "highlights.mp4").read_bytes(), "highlights.mp4")
    st.download_button("Download JSON", (run / "result.json").read_text(), "result.json")
    st.subheader("Movement heatmap (blue is low, red is high)")
    st.image(str(run / "heatmap.jpg"))
    if base:
        st.subheader("Adaptive and baseline on the same video")
        st.dataframe(pd.DataFrame([s, base["summary"]]), hide_index=True)

from backend import rag

@st.cache_resource
def embedder():
    return rag.default_embedder()

st.header("Search processed videos")
question = st.text_input("Ask about events", placeholder="Show people between 20 and 40 seconds")
latest = st.checkbox("Only the video analyzed above", value=True) and "run" in st.session_state
if question:
    try:
        embed = embedder()
    except Exception as e:
        embed = None
        st.warning(f"Semantic ranking is off, showing filtered results: {e}")
    video = st.session_state.run[0].name if latest else None
    hits = rag.search(question, ROOT / "data", video, embed)
    text, source = rag.answer(question, hits)
    st.text(text)
    st.caption(f"Answered by: {source}")
    for e in hits[:6]:
        st.image(e["evidence_annotated"], width=360,
                 caption=f'Video {e["video"][:6]}, event {e["event_id"]}, {e["start"]}s to {e["end"]}s')

import json
import cv2
from backend import rules

st.header("Monitoring rules")
if "run" not in st.session_state:
    st.info("Analyze a video first.")
else:
    run = st.session_state.run[0]
    xs = st.slider("Selected area, left to right (%)", 0, 100, (0, 100))
    ys = st.slider("Selected area, top to bottom (%)", 0, 100, (0, 100))
    img = cv2.imread(str(run / "heatmap.jpg"))
    h, w = img.shape[:2]
    cv2.rectangle(img, (xs[0] * w // 100, ys[0] * h // 100), (xs[1] * w // 100, ys[1] * h // 100), (255, 255, 255), 2)
    st.image(img, channels="BGR")
    text = st.text_input("Rule", "Alert me when more than 2 people remain inside the selected area for longer than 5 seconds")
    if st.button("Read rule"):
        try:
            st.session_state.rule = (text, *rules.parse(text))
        except ValueError as e:
            st.session_state.pop("rule", None)
            st.error(str(e))
    if "rule" in st.session_state and st.session_state.rule[0] == text:
        _, rule, source = st.session_state.rule
        st.json(rule.model_dump())
        st.caption(f"Read by: {source}")
        if st.button("Run rule"):
            record = json.loads((run / "detections.json").read_text())
            alerts = rules.evaluate(rule, record, (xs[0] / 100, ys[0] / 100, xs[1] / 100, ys[1] / 100))
            if alerts:
                st.warning(f"{len(alerts)} alert(s). Please review the footage.")
                st.dataframe(alerts)
            else:
                st.success("The rule was not triggered by the detections.")

from backend import anomaly

st.header("Unusual events")
rows = anomaly.load_events(ROOT / "data")
if rows:
    with st.expander("Event feature statistics"):
        st.dataframe(pd.DataFrame(rows)[anomaly.FEATURES].describe())
try:
    flagged = anomaly.flag(rows)
    st.caption("Statistically different from your other events. Roughly 10% get flagged even if all are normal.")
    st.dataframe(flagged, hide_index=True)
except ValueError as e:
    st.info(str(e))

from backend import report

if "run" in st.session_state:
    st.header("PDF report")
    st.download_button("Download PDF", report.build_pdf(st.session_state.run[0]).read_bytes(), "report.pdf")
