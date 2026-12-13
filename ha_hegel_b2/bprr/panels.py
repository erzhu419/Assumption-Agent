"""Frozen BPRR panels. Only regeneration needs the pinned local dataset caches."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from .. import cohort, lean_preflight, lean_verifier
from ..checkpoint import digest

ARMS = ("00", "10", "01", "11")
PANELS = {
    "a": Path(__file__).with_name("stage_a_panel.json"),
    "b_diag": Path(__file__).with_name("stage_b_diag_panel.json"),
}
PANEL_SHA256 = {
    "a": "0305efedb3c6991e2dcb5f02317c03fa8dd733639052de59f067c86ab2df104a",
    "b_diag": "b67a1da426d1d3b5c7759cebdeb31be0b185abbf5b158f2108b97a065347523d",
}
_VALIDATION_SHA = "d158e71e84427c3a61d0cd261d8eef00b1d674b3c418b57ad7ef4eee5a145dac"
_TRAIN_SHA = "392598ce1b9c9479aff87f41b6025b5046928ed8758e7e6b0ba0e262c7cbf776"
_TRAIN = (Path.home() / ".cache/huggingface/hub/datasets--HaimingW--PutnamBench-lean4"
          / "snapshots/b50aeaa4e64c606b594edc3079586f11f19d2886/data/train-00000-of-00001.parquet")
_NAME_FIXES = {"asserts": "putnam_1974_a3", "putnam_1993_b5:": "putnam_1993_b5"}
_STAGE_B_EXCLUDED = {
    "putnam_2017_b3": (
        "Upstream Irrational (f 1/2) parses as Irrational ((f 1) / 2). "
        "The intended Irrational (f (1/2)) overlaps ProofNet R13 exercise_2017_b3."
    ),
}


def _check_split(stage: str, split: str) -> None:
    if stage not in PANELS:
        raise ValueError(f"Unknown stage {stage!r}")
    if stage == "a" and split != "validation":
        raise PermissionError("Only ProofNet-v2 validation is permitted")
    if stage == "b_diag" and split != "train":
        raise PermissionError("Only PutnamBench-lean4 train is permitted")


def load_proofnet(split: str = "validation") -> list[dict]:
    _check_split("a", split)
    # Fail before entering the frozen loader's optional download path.
    if sha256(cohort.CACHE_PATH.read_bytes()).hexdigest() != _VALIDATION_SHA:
        raise ValueError("ProofNet validation cache drift")
    return cohort.load_validation(split)


def _stage_a(rows: list[dict]) -> dict:
    from ..validation_transfer import eligible

    # The original pilot's first 20 draws all passed. Replay just that ranking,
    # then bind it and the prior rounds to their archived IDs, without solutions.
    remaining = rows.copy()
    random.Random(42).shuffle(remaining)
    counts = Counter()
    pilot = []
    for _ in range(20):
        row = min(remaining, key=lambda r: min(counts[tag] for tag in r["domain_tags"]))
        remaining.remove(row)
        pilot.append(row)
        counts.update(row["domain_tags"])
    ordered = eligible(rows, pilot)
    prior = [r["id"] for r in pilot + ordered[:78]]
    if digest(prior) != "c3792ec4a764fce4065097ae9caa47e8951bbafa0fe99018750c0743fa8d0356":
        raise ValueError("Seed-42 pilot or prior R13–R38 selection changed")
    ranked = {r["id"] for r in pilot + ordered}
    collisions = [r["id"] for r in rows if r["id"] not in ranked]
    selected = ordered[78:110]
    excluded = set(prior + collisions)
    ids = {r["id"] for r in selected}
    if len(excluded) != 103 or len(ids) != 32 or ids & excluded:
        raise ValueError("Stage A overlap or exclusion count changed")
    return dict(dataset=cohort.DATASET, split="validation", source_sha256=_VALIDATION_SHA,
                excluded=dict(pilot=prior[:20], dedup=collisions, r13=prior[20:44],
                              r15=prior[44:68], r20=prior[68:88], r38=prior[88:]),
                targets=[dict(r, split="validation") for r in selected])


def _putnam_row(raw: dict) -> dict | None:
    _check_split("b_diag", raw["split"])
    name = _NAME_FIXES.get(raw["name"], raw["name"])
    text = raw["full_text"]
    if "_solution" in text or text.count("sorry") != 1:
        return None
    # Each pinned train item has one docstring. Keep its natural-language
    # problem separate from the executable header and declaration.
    header, doc_start, rest = text.partition("/--")
    doc, doc_end, statement = rest.partition("-/")
    if not (doc_start and doc_end and re.fullmatch(r"putnam_\d{4}_[ab][1-6]", name)):
        raise ValueError(f"Malformed Putnam item {name}")

    def clean(part):
        return re.sub(r"(?m)^[ \t]*--[^\n]*(?:\n|\Z)", "", part).strip()

    header, statement = clean(header), clean(statement)
    if (not re.match(rf"theorem\s+{name}\b", statement)
            or not lean_verifier._PLACEHOLDER.search(lean_verifier.mask_proof_text(statement))):
        raise ValueError(f"Unexpected theorem or placeholder for {name}")
    tags = raw["tags"]
    if name == "putnam_1993_b5" and not tags:
        tags = ["geometry"]  # Untagged Euclidean plane problem.
    return dict(id=name, name=name, split="train", header=header, formal_statement=statement,
                nl_statement=doc.strip(), domain_tags=tags, subject=tags[0],
                tier=(int(name[-1]) + 1) // 2)


def load_putnam(split: str = "train") -> list[dict]:
    _check_split("b_diag", split)
    from pyarrow.parquet import ParquetFile

    if sha256(_TRAIN.read_bytes()).hexdigest() != _TRAIN_SHA:
        raise ValueError("Putnam train cache drift")
    data = ParquetFile(_TRAIN).read(columns=["split", "name", "tags", "full_text"])
    rows = [item for raw in data.to_pylist() if (item := _putnam_row(raw)) is not None]
    if len(rows) != 186 or len({r["id"] for r in rows}) != 186:
        raise ValueError("Unexpected pure-Prop training pool")
    return rows


def _stage_b_diag(rows: list[dict]) -> dict:
    # Keep the v1 tie-breaker and apply the v2 exclusion before stratification.
    eligible = [r for r in rows if r["id"] not in _STAGE_B_EXCLUDED]
    counts = Counter()
    selected = []
    for tier, size in enumerate((6, 4, 2), 1):
        pool = sorted((r for r in eligible if r["tier"] == tier),
                      key=lambda r: sha256(("BPRR/v1/putnam/" + r["id"]).encode()).digest())
        for _ in range(size):
            row = min(pool, key=lambda r: counts[r["subject"]])
            pool.remove(row)
            selected.append(row)
            counts[row["subject"]] += 1
    return dict(dataset="HaimingW/PutnamBench-lean4", split="train", source_sha256=_TRAIN_SHA,
                previous_sha256="25c053633a6f26c337d9c515dd7f7f30b4f1a130d8e1f382c67948d01b2faaa3",
                pure_prop_pool=len(rows), excluded=_STAGE_B_EXCLUDED.copy(),
                eligible_pool=len(eligible), targets=selected)


def build_manifest(stage: str, *, split: str | None = None) -> dict:
    """Rebuild and check the exact draw. Never substitute a row after a failure."""
    if split is None:
        split = "validation" if stage == "a" else "train"
    _check_split(stage, split)
    spec = _stage_a(load_proofnet(split)) if stage == "a" else _stage_b_diag(load_putnam(split))
    targets = spec["targets"]
    ranked = sorted(targets, key=lambda r: digest(["BPRR/order/v1", stage, r["id"]]))
    for offset, row in enumerate(ranked):
        row["order"] = [ARMS[(offset + j) % 4] for j in (0, 1, 3, 2)]

    def check(row):
        # Cold simultaneous Mathlib imports can dominate the offline panel build.
        result = lean_verifier.typecheck_statement(row["header"], row["formal_statement"], timeout=150)
        lean_preflight.ensure_verification(result)
        if not result.proved:
            raise ValueError(f"Panel typecheck failed for {row['id']}\n{result.raw_output}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, targets))
    spec.update(stage=stage, schema=2 if stage == "b_diag" else 1)
    return dict(spec, sha256=digest(spec))


def load_panel(stage: str, *, split: str | None = None) -> list[dict]:
    """Read only the pinned panel, independently of the source datasets."""
    if split is None:
        split = "validation" if stage == "a" else "train"
    _check_split(stage, split)
    spec = json.loads(PANELS[stage].read_text(encoding="utf-8"))
    expected = spec.pop("sha256")
    if expected != PANEL_SHA256[stage] or digest(spec) != expected:
        raise ValueError(f"Frozen panel drift for {stage}")
    return spec["targets"]
