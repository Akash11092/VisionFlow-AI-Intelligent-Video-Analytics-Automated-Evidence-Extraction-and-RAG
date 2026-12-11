"""SQLite filters + Chroma similarity retrieval, then a grounded local-LLM answer with a safe fallback."""
import json, os, re, sqlite3, urllib.request
from pathlib import Path

VEHICLES = ["car", "truck", "bus", "motorcycle", "bicycle"]
SYNONYMS = {"person": ["person"], "people": ["person"], "vehicle": VEHICLES,
            **{v: [v] for v in VEHICLES}, "dog": ["dog"], "cat": ["cat"]}

def default_embedder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return lambda texts: model.encode(texts).tolist()

def describe(e):
    return (f'{", ".join(e["objects"]) or "unrecognised object"} moving, direction {e["direction"]}, '
            f'at {e["location"]} of frame, from {e["start"]}s to {e["end"]}s')

def load(data):
    """Rebuild the SQLite table from saved runs, so deleted videos disappear."""
    Path(data).mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(Path(data) / "events.db")
    db.execute("CREATE TABLE IF NOT EXISTS events(key TEXT PRIMARY KEY, video TEXT, start REAL, end REAL, data TEXT)")
    db.execute("DELETE FROM events")
    for f in Path(data).glob("*/result.json"):
        for e in json.loads(f.read_text())["events"]:
            video = f.parent.name
            db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (f'{video}:{e["event_id"]}', video,
                       e["start"], e["end"], json.dumps({**e, "video": video})))
    db.commit()
    return db

def search(question, data, video=None, embed=None, k=5):
    q = question.lower()
    sql, args = "SELECT key, data FROM events WHERE 1=1", []
    if video:
        sql, args = sql + " AND video=?", [video]
    num = r"(\d+(?:\.\d+)?)"
    if m := re.search(rf"between {num}\D+?{num}", q):
        sql, args = sql + " AND end>=? AND start<=?", args + [float(m[1]), float(m[2])]
    elif m := re.search(rf"(after|before) {num}", q):
        sql, args = sql + (" AND end>?" if m[1] == "after" else " AND start<?"), args + [float(m[2])]
    db = load(data)
    rows = [(key, json.loads(d)) for key, d in db.execute(sql + " ORDER BY video, start", args)]
    db.close()
    labels = {l for word, ls in SYNONYMS.items() if re.search(rf"\b{word}s?\b", q) for l in ls}
    if labels:
        rows = [r for r in rows if labels & set(r[1]["objects"])]
    if not rows:
        return []
    if re.search(r"\b(first|earliest)\b", q):
        return [rows[0][1]] if video else [e for _, e in rows if e["start"] == min(r[1]["start"] for r in rows)]
    if re.search(r"\b(how many|all|summar\w*|count)\b", q) or embed is None:
        return [e for _, e in rows]
    import chromadb
    col = chromadb.PersistentClient(path=str(Path(data) / "vector_store")).get_or_create_collection("events")
    keys = [key for key, _ in rows]
    have = set(col.get(ids=keys)["ids"])
    new = [(key, describe(e)) for key, e in rows if key not in have]
    if new:
        ids, docs = map(list, zip(*new))
        col.add(ids=ids, documents=docs, embeddings=embed(docs), metadatas=[{"key": i} for i in ids])
    found = col.query(query_embeddings=embed([question]), n_results=min(k, len(keys)),
                      where={"key": {"$in": keys}})["ids"][0]
    return [dict(rows)[key] for key in found]

def ollama(prompt):
    body = json.dumps({"model": os.getenv("OLLAMA_MODEL", "llama3.2:1b"), "prompt": prompt,
                       "stream": False, "format": "json", "options": {"temperature": 0}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["response"]

def answer(question, hits, llm=ollama):
    """Returns (text, source). Counts and empty results never go to the LLM."""
    if not hits:
        return "This could not be determined: no indexed event matches.", "rules"
    listing = "\n".join(f'[{e["video"][:6]}:{e["event_id"]}] {describe(e)}' for e in hits)
    if re.search(r"\b(how many|count)\b", question.lower()):
        return f"{len(hits)} matching events. Exact numbers of unique objects cannot be determined.\n{listing}", "rules"
    prompt = ("Answer ONLY from these events. Never guess identity or intent. If they do not answer it, say it "
              'cannot be determined. Reply as JSON {"answer": "...", "sources": ["id"]}.\n'
              f"Events:\n{listing}\nQuestion: {question}")
    try:
        out = json.loads(llm(prompt))
        valid = {f'{e["video"][:6]}:{e["event_id"]}' for e in hits}
        sources = {s.strip("[]") for s in out["sources"]}
        if sources and sources <= valid and out["answer"].strip():
            return f'{out["answer"]}\n\nSources: {", ".join(sorted(sources))}', "local LLM, check against evidence"
    except Exception:
        pass
    return "Matching events:\n" + listing, "rules (LLM unavailable or answer rejected)"
