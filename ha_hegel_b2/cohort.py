"""Blind validation custody and deterministic, Lean-checked cohort selection."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from typing import TypedDict

DATASET = "UDACA/proofnet-v2-lean4"
VALIDATION_SIZE = 185
CACHE_PATH = Path(__file__).resolve().parents[1] / "_custodian_staging/proofnet_v2_valid.json"
_REVISION = "46b2264c163cb178f441ebafb1c32d5d04bc27ce"
_VALIDATION_FILE = "data/validation-00000-of-00001.parquet"
_COLUMNS = ("name", "split", "header", "formal_statement", "nl_statement")
_DOMAIN_PATTERNS = {
    "algebra": r"\b(?:group|commGroup|addGroup|addCommGroup|subgroup|monoid|commMonoid|"
               r"ring|commRing|semiRing|divisionRing|field|isField|isDomain|ideal|polynomial|"
               r"algebra(?:ic)?|irreducible|quaternion|sylow|isomorph\w*|mulEquiv|isUnit)s?\b",
    "analysis": r"\b(?:tendsto|summable|hasSum|integrab\w*|integrat\w*|differenti\w*|hasDeriv\w*|deriv|"
                r"uniformly continuous|uniformContinuous\w*|converg\w*|diverg\w*|cauchy\w*|"
                r"limit|infimum|supremum|sInf|sSup|power series|intervalIntegral)\b|∫",
    "topology": r"\b(?:topolog\w*|metric\s+space|metricSpace|isOpen|isClosed|isOpenMap|"
                r"open (?:set|subset|map)|closed (?:set|subset|subspace)|compact\w*|"
                r"isCompact|[a-z]*connected\w*|dense\w*|closure|interior|hausdorff|"
                r"neighbou?rhoods?|continuous\w*|separab\w*)\b",
    "number_theory": r"\b(?:(?<!\\)prime\w*|composite|congruen\w*|modulo|modEq|divisib\w*|divides|"
                     r"coprime|gcd|lcm|totient|zmod|legendreSym|jacobiSym|"
                     r"integer squares|irrational\w*|rational number|gaussianInt|gaussian integers?|odd|even)\b|∣",
    "linear_algebra": r"\b(?:linear\s+(?:maps?|algebra|operators?)|linearMap|linearEquiv|"
                      r"linearIndependent|vector\s+spaces?|submodule|inner[ -]product|"
                      r"innerProductSpace|orthogon\w*|finiteDimensional|finrank|matrix|matrices|"
                      r"eigen\w*|self.adjoint|euclideanSpace)\b",
    "complex": r"\b(?:complex|holomorphic|meromorphic|complexPlane)\b|ℂ|\\mathbb\{C\}",
}
DOMAINS = tuple(_DOMAIN_PATTERNS)


class Theorem(TypedDict):
    id: str
    name: str
    header: str
    formal_statement: str
    nl_statement: str
    domain_tags: list[str]


def classify_domains(header: str, formal_statement: str, nl_statement: str) -> list[str]:
    # Imports and open namespaces are usually shared by a whole textbook.
    declarations = re.sub(r"(?m)^(?:import|open)\b.*$", "", header)
    content = "\n".join((declarations, formal_statement, nl_statement))
    tags = [tag for tag, pattern in _DOMAIN_PATTERNS.items() if re.search(pattern, content, re.I)]
    if tags:
        return tags
    for clue, tag in (("LinearMap", "linear_algebra"), ("TopologicalSpace", "topology"),
                      ("Subgroup", "algebra"), ("Ideal", "algebra"), ("Real", "analysis")):
        if re.search(rf"\b{clue}\b", header):
            return [tag]
    return ["number_theory"] if re.search(r"[ℕℤℚ]", formal_statement) else ["algebra"]


def _read_validation_parquet() -> list[dict]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from pyarrow.parquet import ParquetFile

    options = dict(repo_id=DATASET, filename=_VALIDATION_FILE, revision=_REVISION,
                   repo_type="dataset")
    # A dataset builder can prepare every split even when asked for just one.
    try:
        path = hf_hub_download(**options, local_files_only=True)
    except LocalEntryNotFoundError:
        path = hf_hub_download(**options, cache_dir=CACHE_PATH.parent / "hf_cache")
    return ParquetFile(path).read(columns=_COLUMNS).to_pylist()


def load_proofnet(split: str = "validation") -> list[Theorem]:
    """Load only the pinned validation shard and cache its inputs locally."""
    if split != "validation":
        raise PermissionError("Only the ProofNet-v2 validation split is permitted")
    cached = CACHE_PATH.is_file()
    if cached:
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if (cache["dataset"], cache["revision"], cache["split"]) != (DATASET, _REVISION, split):
            raise ValueError("ProofNet-v2 validation cache provenance mismatch")
        rows = cache["rows"]
    else:
        rows = _read_validation_parquet()
    if len(rows) != VALIDATION_SIZE or any(row.get("split") != "valid" for row in rows):
        raise ValueError(f"Expected exactly {VALIDATION_SIZE} sealed ProofNet-v2 validation rows")
    if not cached:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE_PATH.parent) as directory:
            temporary = Path(directory) / CACHE_PATH.name
            payload = dict(dataset=DATASET, revision=_REVISION, split=split, rows=rows)
            temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            temporary.replace(CACHE_PATH)

    names = Counter(row["name"] for row in rows)
    return [
        Theorem(id=row["name"] if names[row["name"]] == 1 else f'{row["name"]}-{index:03d}',
                name=row["name"], header=row["header"], formal_statement=row["formal_statement"],
                nl_statement=row["nl_statement"],
                domain_tags=classify_domains(row["header"], row["formal_statement"], row["nl_statement"]))
        for index, row in enumerate(rows)
    ]


load_validation = load_proofnet


def select_pilot_cohort(n: int = 20, seed: int = 42) -> list[Theorem]:
    """Balance undersampled domains in seeded order and retain only clean statements."""
    from .lean_verifier import typecheck_statement

    if not 1 <= n <= VALIDATION_SIZE:
        raise ValueError(f"Cohort size must be between 1 and {VALIDATION_SIZE}")
    remaining = load_proofnet()
    random.Random(seed).shuffle(remaining)
    selected: list[Theorem] = []
    counts: Counter[str] = Counter()
    failures = []

    def check(row: Theorem):
        return typecheck_statement(row["header"], row["formal_statement"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        while remaining and len(selected) < n:
            projected = counts.copy()
            batch = []
            for _ in range(min(4, len(remaining), n - len(selected))):
                row = min(remaining, key=lambda row: min(projected[tag] for tag in row["domain_tags"]))
                remaining.remove(row)
                projected.update(row["domain_tags"])
                batch.append(row)
            for row, result in zip(batch, pool.map(check, batch)):
                if result.proved:
                    selected.append(row)
                    counts.update(row["domain_tags"])
                else:
                    failures.append(f'{row["id"]}: {result.raw_output}')
    if len(selected) != n:
        raise RuntimeError(f"Only {len(selected)}/{n} validation statements typechecked.\n"
                           + "\n".join(failures[:3]))
    return selected
