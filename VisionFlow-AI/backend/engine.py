"""Phase 1 pipeline: motion gate -> YOLO + ByteTrack -> events -> evidence, heatmap, highlights."""
import json, time
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np

WIDTH = 640

def yolo_detector(weights="yolo11n.pt", conf=0.35):
    from ultralytics import YOLO
    model = YOLO(weights)  # downloads once on first use; new instance resets tracker IDs
    def detect(frame):
        r = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf,
                        imgsz=640, device="cpu", verbose=False)[0]
        return [{"label": r.names[int(b.cls)], "conf": round(float(b.conf), 3),
                 "id": int(b.id) if b.id is not None else None,
                 "box": [int(v) for v in b.xyxy[0]]} for b in r.boxes]
    return detect

def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                return
            h, w = f.shape[:2]
            if w > WIDTH:
                f = cv2.resize(f, (WIDTH, int(h * WIDTH / w) // 2 * 2))
            yield f
    finally:
        cap.release()

def clock(s):
    return f"{int(s // 60):02d}:{s % 60:04.1f}"

def annotate(frame, dets, t):
    out = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(out, f'{d["label"]} #{d["id"]} {d["conf"]:.2f}', (x1, max(15, y1 - 5)), 0, 0.5, (0, 200, 255), 1)
    cv2.putText(out, clock(t), (8, out.shape[0] - 8), 0, 0.6, (255, 255, 255), 2)
    return out

def group(indices, max_gap):
    groups = []
    for i in indices:
        if groups and i - groups[-1][-1] <= max_gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups

def analyze(video, outdir, detector, adaptive=True, min_area=0.003, merge_gap=1.5, padding=1.0, progress=None):
    start = time.perf_counter()
    cap = cv2.VideoCapture(str(video))
    fps, expected = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not fps or fps <= 0 or expected <= 0:
        raise ValueError("Cannot read this video. Upload a valid MP4.")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32)
    kernel = np.ones((3, 3), np.uint8)
    motion, dets, heat, calls, camera_warn, total, infer = {}, {}, None, 0, 0, 0, 0.0
    for i, f in enumerate(frames(video)):
        total += 1
        mask = mog.apply(cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0))
        mask = cv2.morphologyEx((mask > 200).astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        if heat is None:
            heat, background = np.zeros(mask.shape, np.float32), f.copy()
        boxes = [cv2.boundingRect(c) for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                 if cv2.contourArea(c) >= min_area * mask.size]
        fraction = (mask > 0).mean()
        moving = bool(boxes) and i > 2  # first frames only initialise the background
        if moving and fraction > 0.6:  # whole-frame change: camera shake or lighting
            camera_warn, moving = camera_warn + 1, False
        if moving:
            x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
            motion[i] = (fraction, (x + w / 2) / mask.shape[1], (y + h / 2) / mask.shape[0], [x, y, x + w, y + h])
            heat += mask > 0
        if not adaptive or moving or i % max(1, round(fps)) == 0:
            t0 = time.perf_counter()
            dets[i] = detector(f)
            infer += time.perf_counter() - t0
            calls += 1
        if progress and i % 10 == 0:
            progress(min(i / expected, 0.9))
    if not total:
        raise ValueError("No frames could be decoded. The file may be corrupted.")

    events, best = [], {}
    for g in group(sorted(motion), merge_gap * fps):
        if len(g) < 0.3 * fps:
            continue
        found = [d for i in g for d in dets.get(i, [])]
        labels = sorted({d["label"] for d in found})
        def score(i):  # confidence x motion x sharpness: one evidence frame per event
            return (1 + max((d["conf"] for d in dets.get(i, [])), default=0)) * motion[i][0]
        top = sorted(g, key=score, reverse=True)[:10]
        peak = max(g, key=lambda i: motion[i][0])
        (_, x0, y0, _), (_, x1, y1, _) = motion[g[0]], motion[g[-1]]
        dx, dy = x1 - x0, y1 - y0
        direction = ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("down" if dy > 0 else "up")
        cx, cy = np.mean([[motion[i][1], motion[i][2]] for i in g], axis=0)
        eid = len(events) + 1
        events.append({
            "event_id": eid, "start": round(g[0] / fps, 2), "end": round((g[-1] + 1) / fps, 2),
            "peak": round(peak / fps, 2), "objects": labels,
            "track_ids": sorted({d["id"] for d in found if d["id"] is not None}),
            "max_confidence": max((d["conf"] for d in found), default=None),
            "location": f'{["top", "middle", "bottom"][min(int(cy * 3), 2)]}-{["left", "centre", "right"][min(int(cx * 3), 2)]}',
            "direction": direction if max(abs(dx), abs(dy)) > 0.1 else "no clear direction",
            "motion_box": motion[peak][3],
            "mean_motion": round(float(np.mean([motion[i][0] for i in g])), 4),
            "speed": round(float(sum(np.hypot(motion[b][1] - motion[a][1], motion[b][2] - motion[a][2])
                                     for a, b in zip(g, g[1:])) * fps / len(g)), 4),
            "object_count": max((len(dets.get(i, [])) for i in g), default=0),
            "description": f'{", ".join(labels) or "unrecognised"} movement'})
        best[eid] = top

    spans = []
    for e in events:
        a, b = max(0, int((e["start"] - padding) * fps)), min(total, int((e["end"] + padding) * fps))
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    wanted = {i for ids in best.values() for i in ids}
    kept, writer, highlight_frames, sharp = {}, None, 0, {}
    for i, f in enumerate(frames(video)):
        if i in wanted:
            sharp[i] = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            kept[i] = f.copy()
        if any(a <= i < b for a, b in spans):
            if writer is None:
                writer = imageio_ffmpeg.write_frames(str(out / "highlights.mp4"), (f.shape[1], f.shape[0]),
                                                     fps=fps, pix_fmt_in="bgr24", macro_block_size=2)
                writer.send(None)
            writer.send(np.ascontiguousarray(annotate(f, dets.get(i, []), i / fps)))
            highlight_frames += 1
    if writer:
        writer.close()
    for e in events:
        i = max(best[e["event_id"]], key=lambda j: np.log1p(sharp[j]) * motion[j][0] *
                (1 + max((d["conf"] for d in dets.get(j, [])), default=0)))
        raw, marked = out / f'event{e["event_id"]}.jpg', out / f'event{e["event_id"]}_annotated.jpg'
        cv2.imwrite(str(raw), kept[i])
        cv2.imwrite(str(marked), annotate(kept[i], dets.get(i, []), i / fps))
        e.update(evidence=str(raw), evidence_annotated=str(marked))

    colour = cv2.applyColorMap((heat / max(heat.max(), 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(str(out / "heatmap.jpg"), cv2.addWeighted(background, 0.6, colour, 0.4, 0))
    duration = total / fps
    moving_s = sum(e["end"] - e["start"] for e in events)
    summary = {
        "mode": "adaptive" if adaptive else "baseline", "duration": round(duration, 2),
        "movement": round(moving_s, 2), "inactive": round(duration - moving_s, 2), "events": len(events),
        "total_frames": total, "inference_calls": calls,
        "inference_reduction_pct": round(100 * (1 - calls / total), 1),
        "avg_inference_ms": round(1000 * infer / max(calls, 1), 1),
        "highlights_seconds": round(highlight_frames / fps, 2),
        "review_reduction_pct": round(100 * (1 - highlight_frames / total), 1),
        "camera_motion_frames": camera_warn, "processing_seconds": round(time.perf_counter() - start, 2)}
    result = {"summary": summary, "events": events}
    (out / "detections.json").write_text(json.dumps(
        {"fps": fps, "width": background.shape[1], "height": background.shape[0], "frames": dets}))
    (out / "result.json").write_text(json.dumps(result, indent=2))
    return result
