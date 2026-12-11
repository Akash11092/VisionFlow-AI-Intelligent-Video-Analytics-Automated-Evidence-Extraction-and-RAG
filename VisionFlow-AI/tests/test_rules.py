import pytest
from backend import rules

TEXT = "Alert me when more than two people remain inside the selected area for longer than five seconds."
no_llm = lambda p: '{"unsupported": true}'

def record(seconds, people):
    box = {"label": "person", "box": [10, 10, 20, 50]}
    return {"fps": 1, "width": 100, "height": 100, "frames": {str(i): [box] * people for i in range(seconds)}}

def test_parse_and_evaluate():
    r, _ = rules.parse(TEXT, no_llm)
    assert (r.count, r.duration_seconds, r.operator) == (2, 5, "greater_than")
    assert len(rules.evaluate(r, record(8, 3), (0, 0, 1, 1))) == 1
    assert rules.evaluate(r, record(4, 3)) == []
    assert rules.evaluate(r, record(8, 2)) == []
    assert rules.evaluate(r, record(8, 3), (0.5, 0.5, 1, 1)) == []

def test_rejects_unsupported():
    for llm in (no_llm, lambda p: '{"code": "import os"}'):
        with pytest.raises(ValueError):
            rules.parse("Alert me if someone looks suspicious", llm)
