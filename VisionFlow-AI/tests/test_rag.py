import json
from backend import rag

def setup(tmp):
    (tmp / "vid123").mkdir()
    ev = lambda i, s, o: {"event_id": i, "start": s, "end": s + 3, "objects": [o],
                          "direction": "left", "location": "middle-centre"}
    (tmp / "vid123" / "result.json").write_text(json.dumps({"events": [ev(1, 8, "person"), ev(2, 24, "car")]}))

def embed(texts):
    return [[float("car" in t or "vehicle" in t), float("person" in t), 0.1] for t in texts]

def test_filters_and_vector_search(tmp_path):
    setup(tmp_path)
    ids = lambda q: [e["event_id"] for e in rag.search(q, tmp_path, embed=embed)]
    assert ids("show vehicles") == [2]
    assert ids("movement between 0 and 15") == [1]
    assert ids("first movement") == [1]
    assert ids("any dogs") == []

def test_grounding(tmp_path):
    setup(tmp_path)
    hits = rag.search("what happened", tmp_path)
    fake = lambda p: '{"answer": "x", "sources": ["vid123:99"]}'
    assert "rejected" in rag.answer("what happened", hits, fake)[1]
    good = lambda p: '{"answer": "A person moved.", "sources": ["vid123:1"]}'
    assert "local LLM" in rag.answer("what happened", hits, good)[1]
    assert "could not" in rag.answer("dogs?", [], fake)[0]
