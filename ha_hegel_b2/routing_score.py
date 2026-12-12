"""Score after prediction, generation and signed kernel replay are sealed."""
from collections import Counter
import json
from pathlib import Path
import sys

from .signed_routing import freeze, parse, read_items, REFERENCE
from .spectrum import STANDARD


def score(first, answers, refs):
    result = Counter(first_match=0, accepted=0, refuted=0, false_accept=0,
                     false_reject=0, unknown=0, attempts=0, first_verified=0)
    for pred, got, wanted in zip(first, answers, refs, strict=True):
        if type(wanted) is not bool or type(pred) is not bool:
            raise ValueError("non-Boolean reference or prediction")
        result["first_match"] += pred == wanted
        result["first_verified"] += got is pred
        result["attempts"] += 1 if got is pred else 2
        if got is None:
            result["unknown"] += 1
        elif got is wanted:
            result["accepted" if wanted else "refuted"] += 1
        else:
            result["false_accept" if got else "false_reject"] += 1
    return dict(result)


def evaluate(dest):
    if not (dest/"frozen.json").is_file():
        raise ValueError("missing frozen predictions")
    rows, plans, _ = freeze(dest)
    checked = json.loads((dest/"signed.json").read_text())
    run = json.loads((dest/"attempts.json").read_text())
    for k, item in run.items():
        if "error" not in item and parse((dest/(k+".txt")).read_text(), len(rows)) != item["answers"]:
            raise ValueError("trace inconsistent")
        for i, got in enumerate(item["answers"]):
            if got is not None and set(checked["axioms"][f"verified{i}{int(got)}"])-STANDARD:
                raise ValueError("unexpected axioms")
    refs = read_items(dest/"blind_answers.json", REFERENCE)
    result = {k: {**score(first, run[k]["answers"], refs), "seconds": run[k].get("seconds")}
              for k, first in plans.items()}
    result["panel"] = dict(by_kind=dict(Counter(row["claim"] for row in rows)),
                           positive=sum(refs), negative=len(refs)-sum(refs),
                           unique=len({json.dumps(r, sort_keys=True) for r in rows}),
                           replay_seconds=checked["seconds"])
    (dest/"score.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
