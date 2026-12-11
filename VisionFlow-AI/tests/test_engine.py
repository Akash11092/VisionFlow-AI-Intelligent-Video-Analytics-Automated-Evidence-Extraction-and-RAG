import cv2, numpy as np, pytest
from backend.engine import analyze

SPANS = [(8, 12), (24, 29), (47, 50)]
no_objects = lambda frame: []

def make(path, spans, seconds=60, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(seconds * fps):
        f = np.full((240, 320, 3), 40, np.uint8)
        for a, b in spans:
            if a * fps <= i < b * fps:
                x = 20 + int(220 * (i - a * fps) / ((b - a) * fps))
                cv2.rectangle(f, (x, 90), (x + 50, 160), (230, 230, 230), -1)
        w.write(f)
    w.release()
    return path

def test_timestamps_outputs_and_adaptive(tmp_path):
    v = make(tmp_path / "v.mp4", SPANS)
    a = analyze(v, tmp_path / "a", no_objects)
    b = analyze(v, tmp_path / "b", no_objects, adaptive=False)
    assert len(a["events"]) == 3
    for e, (s, t) in zip(a["events"], SPANS):
        assert abs(e["start"] - s) < 0.6 and abs(e["end"] - t) < 0.6
    assert a["summary"]["inference_calls"] < b["summary"]["inference_calls"] == 600
    assert (tmp_path / "a" / "highlights.mp4").stat().st_size > 0
    assert (tmp_path / "a" / "event3.jpg").exists()
    print(a["summary"])

def test_no_motion(tmp_path):
    r = analyze(make(tmp_path / "v.mp4", [], 5), tmp_path / "o", no_objects)
    assert r["events"] == [] and r["summary"]["review_reduction_pct"] == 100

def test_corrupted(tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError):
        analyze(tmp_path / "bad.mp4", tmp_path / "o", no_objects)
