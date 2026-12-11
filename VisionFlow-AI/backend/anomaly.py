"""Isolation Forest over event features. 'Unusual' means statistically different, not dangerous."""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import IsolationForest

FEATURES = ["duration", "mean_motion", "speed", "object_count"]
MIN_EVENTS = 20

def load_events(data):
    rows = []
    for f in sorted(Path(data).glob("*/result.json")):
        for e in json.loads(f.read_text())["events"]:
            if "speed" in e:  # runs made before this version lack features
                rows.append({"video": f.parent.name[:6], "event_id": e["event_id"], "start": e["start"],
                             **e, "duration": round(e["end"] - e["start"], 2)})
    return [{k: r[k] for k in ["video", "event_id", "start", *FEATURES]} for r in rows]

def flag(rows, share=0.1):
    if len(rows) < MIN_EVENTS:
        raise ValueError(f"Need at least {MIN_EVENTS} events to learn what is usual; found {len(rows)}.")
    X = np.array([[r[f] for f in FEATURES] for r in rows])
    model = IsolationForest(n_estimators=200, contamination=share, random_state=42).fit(X)
    return [{**r, "unusual_score": round(float(-s), 3)}
            for r, s, p in zip(rows, model.score_samples(X), model.predict(X)) if p == -1]
