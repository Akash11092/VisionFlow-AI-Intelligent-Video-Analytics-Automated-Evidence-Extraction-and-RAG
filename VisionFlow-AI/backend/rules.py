"""Plain English -> validated JSON -> fixed rule engine. No generated code is ever executed."""
import json, re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from backend.rag import VEHICLES, ollama

class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    object: Literal["person", "vehicle"]
    zone: Literal["selected_area", "frame"]
    operator: Literal["greater_than", "at_least"]
    count: int = Field(ge=0, le=100)
    duration_seconds: float = Field(ge=0, le=3600)
    action: Literal["alert"] = "alert"

WORDS = "zero one two three four five six seven eight nine ten".split()
PATTERN = re.compile(
    r"alert (?:me )?when (?:(?P<op>more than|at least) (?P<n>\d+)|an?) (?P<obj>person|people|persons|vehicles?) "
    r"(?:enters?|is|are|remains?|stays?)(?: inside| in)? the (?P<zone>selected area|frame)"
    r"(?: for (?:longer than|more than) (?P<secs>\d+(?:\.\d+)?) seconds?)?\.?")

def parse(text, llm=ollama):
    """Returns (Rule, source) or raises ValueError."""
    t = " ".join(text.lower().split())
    for value, word in enumerate(WORDS):
        t = re.sub(rf"\b{word}\b", str(value), t)
    if m := PATTERN.fullmatch(t):
        return Rule(object="vehicle" if m["obj"].startswith("vehicle") else "person",
                    zone=m["zone"].replace(" ", "_"),
                    operator="at_least" if m["op"] in (None, "at least") else "greater_than",
                    count=int(m["n"] or 1), duration_seconds=float(m["secs"] or 0)), "pattern"
    prompt = ('Convert to JSON with exactly: object (person|vehicle), zone (selected_area|frame), operator '
              '(greater_than|at_least), count, duration_seconds, action ("alert"). If it is ambiguous or needs '
              f'anything else, reply {{"unsupported": true}}. Instruction: {text}')
    try:
        return Rule.model_validate(json.loads(llm(prompt))), "local LLM: check the JSON matches your meaning"
    except Exception:
        raise ValueError("Unsupported or ambiguous rule. Example: Alert me when more than 2 people remain "
                         "inside the selected area for longer than 5 seconds.")

def evaluate(rule, record, zone=(0, 0, 1, 1)):
    """zone is (x1, y1, x2, y2) as fractions. An object is inside if its bottom centre is."""
    x1, y1, x2, y2 = zone if rule.zone == "selected_area" else (0, 0, 1, 1)
    labels = VEHICLES if rule.object == "vehicle" else ["person"]
    alerts, streak, last = [], [], None
    def close():
        if streak and (rule.duration_seconds == 0 or streak[-1] - streak[0] > rule.duration_seconds):
            alerts.append({"start": round(streak[0], 2), "end": round(streak[-1], 2)})
        streak.clear()
    for i, dets in sorted((int(k), v) for k, v in record["frames"].items()):
        t = i / record["fps"]
        n = sum(d["label"] in labels and x1 <= (d["box"][0] + d["box"][2]) / 2 / record["width"] <= x2
                and y1 <= d["box"][3] / record["height"] <= y2 for d in dets)
        met = n > rule.count if rule.operator == "greater_than" else n >= rule.count
        if not met or (last is not None and t - last > 1.5):
            close()
        if met:
            streak.append(t)
        last = t
    close()
    return alerts
