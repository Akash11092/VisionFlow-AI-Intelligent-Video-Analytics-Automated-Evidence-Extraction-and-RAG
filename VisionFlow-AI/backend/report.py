import json
from pathlib import Path
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table

def build_pdf(run):
    run = Path(run)
    r = json.loads((run / "result.json").read_text())
    st = getSampleStyleSheet()
    story = [Paragraph("VisionFlow AI report", st["Title"]),
             Table([[k.replace("_", " "), str(v)] for k, v in r["summary"].items()]), Spacer(1, 12),
             Paragraph("Automated detections can be wrong. Review the footage before acting.", st["Italic"])]
    for e in r["events"]:
        story += [Paragraph(f'Event {e["event_id"]}: {e["start"]}s to {e["end"]}s', st["Heading2"]),
                  Paragraph(f'{e["description"]}; {e["location"]}; {e["direction"]}', st["Normal"]),
                  Image(e["evidence_annotated"], width=320, height=240, kind="proportional")]
    SimpleDocTemplate(str(run / "report.pdf")).build(story)
    return run / "report.pdf"
