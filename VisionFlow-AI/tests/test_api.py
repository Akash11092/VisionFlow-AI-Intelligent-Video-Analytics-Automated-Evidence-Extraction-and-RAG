from fastapi.testclient import TestClient
from backend import main
from tests.test_engine import make

def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path / "data")
    monkeypatch.setattr(main, "make_detector", lambda: (lambda frame: []))
    c = TestClient(main.app)
    assert c.post("/api/videos/upload", files={"video": ("a.mp4", b"junk")}).status_code == 400
    video = make(tmp_path / "v.mp4", [(2, 5)], seconds=8)
    vid = c.post("/api/videos/upload", files={"video": ("../x.mp4", video.read_bytes())}).json()["video_id"]
    c.post(f"/api/videos/{vid}/analyze?compare=true")
    assert c.get(f"/api/videos/{vid}/status").json()["status"] == "done"
    assert len(c.get(f"/api/videos/{vid}/events").json()) == 1
    assert c.get(f"/api/reports/{vid}").content.startswith(b"%PDF")
    assert len(c.get("/api/benchmarks").json()) == 1
    assert c.delete(f"/api/videos/{vid}").status_code == 200
    assert c.get(f"/api/videos/{vid}/summary").status_code == 404
