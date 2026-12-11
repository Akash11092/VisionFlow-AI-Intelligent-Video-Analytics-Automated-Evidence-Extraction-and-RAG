"""Full run with real models: python scripts/e2e_check.py [your_video.mp4]
Without a video, builds one from a sample photo shipped with Ultralytics."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from fastapi.testclient import TestClient
from backend import main

def sample(path):
    from ultralytics.utils import ASSETS
    img = cv2.imread(str(ASSETS / "bus.jpg"))
    person = cv2.resize(img[390:910, 40:250], (130, 320))
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    for i in range(600):
        f = np.full((480, 640, 3), 120, np.uint8)
        for a, b in [(8, 12), (24, 29), (47, 50)]:
            if a * 10 <= i < b * 10:
                x = int(500 * (i - a * 10) / ((b - a) * 10))
                f[100:420, x:x + 130] = person
        w.write(f)
    w.release()
    return path

tmp = Path(tempfile.mkdtemp())
video = Path(sys.argv[1]) if len(sys.argv) > 1 else sample(tmp / "sample.mp4")
main.DATA = tmp / "data"
api = TestClient(main.app)
r = api.post("/api/videos/upload", files={"video": ("v.mp4", video.read_bytes())})
r.raise_for_status()
vid = r.json()["video_id"]
api.post(f"/api/videos/{vid}/analyze?compare=true")
status = api.get(f"/api/videos/{vid}/status").json()
print("status", status)
assert status["status"] == "done"
for e in api.get(f"/api/videos/{vid}/events").json():
    print("event", e["start"], e["end"], e["objects"], "ids", e["track_ids"], e["max_confidence"])
b = api.get("/api/benchmarks").json()[0]
for mode in ("adaptive", "baseline"):
    s = b[mode]
    print(mode, "calls", s["inference_calls"], "seconds", s["processing_seconds"], "ms/call", s["avg_inference_ms"])
q = api.post("/api/search", json={"question": "what did the person do?", "video_id": vid}).json()
print("search:", q["answered_by"], "| matches", len(q["events"]))
print("pdf ok", api.get(f"/api/reports/{vid}").content.startswith(b"%PDF"))
