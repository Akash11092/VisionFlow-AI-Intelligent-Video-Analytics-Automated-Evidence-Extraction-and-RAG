"""Local REST API. No authentication: keep it bound to 127.0.0.1."""
import json, logging, re, shutil, uuid
from pathlib import Path
import cv2
from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from backend import engine, rag, report, rules

DATA = Path(__file__).resolve().parents[1] / "data"
MAX_BYTES = 200 * 1024 * 1024
RUNNING = set()
log = logging.getLogger("visionflow")
app = FastAPI(title="VisionFlow AI")
make_detector = engine.yolo_detector

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    video_id: str | None = None

class RuleText(BaseModel):
    text: str = Field(min_length=1, max_length=500)

def folder(video_id):
    if not re.fullmatch(r"[0-9a-f]{32}", video_id) or not (DATA / video_id).is_dir():
        raise HTTPException(404, "Video not found")
    return DATA / video_id

def file(video_id, name):
    path = folder(video_id) / name
    if not path.is_file():
        raise HTTPException(404, "Not available")
    return path

def result(video_id):
    return json.loads(file(video_id, "result.json").read_text())

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/videos/upload", status_code=201)
def upload(video: UploadFile):
    if not (video.filename or "").lower().endswith(".mp4"):
        raise HTTPException(415, "Only MP4 is supported")
    vid = uuid.uuid4().hex
    (DATA / vid).mkdir(parents=True)
    path, size = DATA / vid / "input.mp4", 0  # the client filename is never used on disk
    with path.open("wb") as out:
        while chunk := video.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_BYTES:
                break
            out.write(chunk)
    cap = cv2.VideoCapture(str(path))
    ok = cap.read()[0]
    cap.release()
    if size > MAX_BYTES or not ok:
        shutil.rmtree(DATA / vid)
        raise HTTPException(413 if size > MAX_BYTES else 400, "File too large or not a readable video")
    return {"video_id": vid}

def work(vid, compare):
    run = DATA / vid
    try:
        engine.analyze(run / "input.mp4", run, make_detector())
        if compare:
            engine.analyze(run / "input.mp4", run / "baseline", make_detector(), adaptive=False)
        (run / "status.json").write_text('{"status": "done"}')
    except Exception as e:
        log.exception("Analysis failed for %s", vid)
        (run / "status.json").write_text(json.dumps({"status": "failed", "error": str(e)}))
    finally:
        RUNNING.discard(vid)

@app.post("/api/videos/{video_id}/analyze", status_code=202)
def start(video_id: str, tasks: BackgroundTasks, compare: bool = False):
    folder(video_id)
    if video_id in RUNNING:
        raise HTTPException(409, "Already running")
    RUNNING.add(video_id)
    tasks.add_task(work, video_id, compare)
    return {"status": "running"}

@app.get("/api/videos/{video_id}/status")
def status(video_id: str):
    path = folder(video_id) / "status.json"
    if video_id in RUNNING:
        return {"status": "running"}
    return json.loads(path.read_text()) if path.exists() else {"status": "uploaded"}

@app.get("/api/videos/{video_id}/events")
def events(video_id: str):
    return result(video_id)["events"]

@app.get("/api/videos/{video_id}/summary")
def summary(video_id: str):
    return result(video_id)["summary"]

@app.get("/api/videos/{video_id}/heatmap")
def heatmap(video_id: str):
    return FileResponse(file(video_id, "heatmap.jpg"))

@app.get("/api/videos/{video_id}/highlights")
def highlights(video_id: str):
    return FileResponse(file(video_id, "highlights.mp4"))

@app.get("/api/videos/{video_id}/evidence")
def evidence(video_id: str, event_id: int | None = None):
    if event_id is not None:
        return FileResponse(file(video_id, f"event{event_id}_annotated.jpg"))
    return [f"/api/videos/{video_id}/evidence?event_id={e['event_id']}" for e in result(video_id)["events"]]

@app.post("/api/search")
def search(q: Query):
    if q.video_id:
        folder(q.video_id)
    try:
        embed = rag.default_embedder()
    except Exception:
        log.warning("Embedding model unavailable; using filters only")
        embed = None
    hits = rag.search(q.question, DATA, q.video_id, embed)
    text, source = rag.answer(q.question, hits)
    return {"answer": text, "answered_by": source, "events": hits}

def saved_rules():
    path = DATA / "rules.json"
    return json.loads(path.read_text()) if path.exists() else []

@app.post("/api/rules", status_code=201)
def add_rule(body: RuleText):
    try:
        rule, source = rules.parse(body.text)
    except ValueError as e:
        raise HTTPException(422, str(e))
    item = {"text": body.text, "rule": rule.model_dump(), "read_by": source}
    DATA.mkdir(exist_ok=True)
    (DATA / "rules.json").write_text(json.dumps(saved_rules() + [item]))
    return item

@app.get("/api/rules")
def list_rules():
    return saved_rules()

def summaries(pattern):
    return {p.relative_to(DATA).parts[0]: json.loads(p.read_text())["summary"] for p in DATA.glob(pattern)}

@app.get("/api/analytics")
def analytics():
    s = summaries("*/result.json").values()
    return {"videos": len(s), **{k: round(sum(x[k] for x in s), 2) for k in ("duration", "movement", "events")}}

@app.get("/api/benchmarks")
def benchmarks():
    adaptive = summaries("*/result.json")
    return [{"video_id": v, "adaptive": adaptive.get(v), "baseline": b}
            for v, b in summaries("*/baseline/result.json").items()]

@app.get("/api/reports/{video_id}")
def pdf(video_id: str):
    file(video_id, "result.json")
    return FileResponse(report.build_pdf(DATA / video_id), filename="report.pdf")

@app.delete("/api/videos/{video_id}")
def delete(video_id: str):
    run = folder(video_id)
    if video_id in RUNNING:
        raise HTTPException(409, "Analysis is running")
    if (DATA / "vector_store").exists():
        import chromadb
        col = chromadb.PersistentClient(path=str(DATA / "vector_store")).get_or_create_collection("events")
        ids = [i for i in col.get()["ids"] if i.startswith(video_id)]
        if ids:
            col.delete(ids=ids)
    shutil.rmtree(run)
    rag.load(DATA).close()
    return {"deleted": video_id}
