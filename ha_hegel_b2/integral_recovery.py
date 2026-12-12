"""Verify the post-pilot 015 repair on the original statement. Never update scores."""
from difflib import SequenceMatcher, unified_diff
from hashlib import sha256
import json
from pathlib import Path
import sys
from textwrap import dedent, indent
from time import monotonic

from .lean_verifier import validate_proof_body, verify_proof
from .refutation_replay import check_axioms
from .temporal_lemma import PILOT, lean, prepare

SOURCE = Path(__file__).parent / "lean/Integral015.lean"
ARCHIVE = PILOT / "arm_flat/015-flat.json"
HASHES = {
    "header": "42fdc4e61874b38d6d2a90111201310a1705932caf1a5c7f9247f700eca98380",
    "formal_statement": "809ffd7504d8664e4db85311439204a819c09c8110b8145e803532abae62748d",
}
RECEIPT = "d9c0c2c7b7e63372c978369ca2ec1350b220d2dbe057f2a90e4648e5b7e7e451"


def digest(text):
    return sha256(text.encode()).hexdigest()


def historical():
    row = prepare()[0][14]
    raw = ARCHIVE.read_text()
    if digest(raw) != RECEIPT or row["id"] != "exercise_3_3-005":
        raise ValueError("changed historical evidence")
    archived = json.loads(raw)
    original = archived["attempts"][3]
    if (archived["theorem_id"] != row["id"] or original["verification"]["proved"]
            or original["turn"] != 4):
        raise ValueError("unmatched source proof")
    return row, original


def extract(row, src):
    if any(digest(row[k]) != v for k, v in HASHES.items()):
        raise ValueError("header or declaration changed")
    prefix = row["header"] + "\n\n" + row["formal_statement"].removesuffix("sorry") + "by\n"
    suffix = "\n#print axioms " + row["name"] + "\n"
    if not src.startswith(prefix) or not src.endswith(suffix):
        raise ValueError("proof not bound to original declaration")
    body = dedent(src[len(prefix):-len(suffix)])
    if src != prefix + indent(body, "  ") + suffix:
        raise ValueError("extra declarations or noncanonical indentation")
    validate_proof_body(body)
    return body


def verify(dest):
    row, old = historical()
    src = SOURCE.read_text()
    body = extract(row, src)
    start = monotonic()
    out = lean(src)
    report = dict(id=row["id"], receipt_sha256=RECEIPT, input_hashes=HASHES,
                  source_sha256=digest(src), original_body_sha256=digest(old["proof_body"]),
                  original_status=old["verification"]["proved"], new_model_calls=0,
                  mode="exposed_manual_repair", axioms=check_axioms(out, [row["name"]]),
                  kernel_seconds=monotonic()-start, controls={})
    a, b = old["proof_body"].splitlines(), body.splitlines()
    report.update(original_lines=len(a), repaired_lines=len(b),
                  matching_lines=sum(t.size for t in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()))
    (dest/"repair.diff").write_text("\n".join(unified_diff(a, b, "flat_turn4", "recovered", lineterm=""))+"\n")
    (dest/"kernel.txt").write_text(out)
    stmt = row["formal_statement"]
    flipped = stmt.replace("Real.exp (-a)", "Real.exp a")
    if flipped == stmt:
        raise ValueError("missing perturbation")
    for label, statement, proof in [("original", stmt, body), ("flip", flipped, body),
                                    ("withdraw", stmt, "skip")]:
        t = monotonic()
        result = verify_proof(row["header"], statement, proof)
        item = dict(seconds=monotonic()-t, proved=result.proved, timeout=result.timed_out,
                    errors=[e["category"] for e in result.errors])
        report["controls"][label] = item
        (dest/"integral.json").write_text(json.dumps(report, indent=2))
        if (item["timeout"] or item["proved"] != (label == "original")
                or (label != "original" and not item["errors"])):
            raise ValueError(f"inconclusive verification: {label} {item}")
    return report


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]))))
