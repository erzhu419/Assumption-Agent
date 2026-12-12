"""Audit corrected byte ceilings against committed historical exposure records."""
from pathlib import Path
import json
import sys
from .named_transfer import HEADER, MODES, histories, replay, report
from .typed_retrieval import FILES, R17
from .spectrum import digest


def run(dest):
    files = {k: (R17/(k+".json")).read_text() for k in FILES}
    if {k: digest(s) for k, s in files.items()} != FILES:
        raise ValueError("expected R17 frozen inputs")
    old = json.loads(files["traces"])
    database = {int(k): v for k, v in json.loads(files["library"]).items()}
    pilot = histories()
    traces = {mode: replay(pilot, database, mode) for mode in MODES}
    for mode in ("historical", "indent", "swap"):
        if traces[mode] != old[mode]:
            raise ValueError("unrelated prompt changed")
    corrected = []
    for a, b, h in zip(old["spare"], traces["spare"], traces["historical"], strict=True):
        if a != b:
            if b != h or not a["inserted"]:
                raise ValueError("changed more than a spare insertion")
            corrected.append([a["target"], a["turn"], a["length"]-b["length"]])
        if b["guards"] != h["guards"] or b["tactics"] != h["tactics"]:
            raise ValueError("lost original information")
    data = dict(header_bytes=len(HEADER.encode()), removed=corrected, corrected=report(traces))
    (dest/"delivery.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    (dest/"traces.json").write_text(json.dumps(traces, indent=2, ensure_ascii=False))
    return data


if __name__ == "__main__":
    check = run(Path(sys.argv[1]))
    print(check["header_bytes"], check["removed"], check["corrected"]["spare"])
