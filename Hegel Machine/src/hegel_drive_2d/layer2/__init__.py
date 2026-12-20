"""Fast Gate 4 provenance, atomic output and exact binomial limits."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

NAVSIM_COMMIT = "0a380a9063d7162ec93d0f51e9990ebac585f720"
WOTE_COMMIT = "298957c128a91d41a1c6075bd0bb6e7e845e093f"


def file_sha256(path):
    from ..layer15.shards import _file_digest
    return _file_digest(Path(path))


def atomic_write(path, data: bytes):
    from ..layer15.shards import _atomic
    with _atomic(Path(path)) as handle:
        handle.write(data)


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def pins(navsim_checkout=None, wote_checkout=None):
    result = dict(navsim_commit=NAVSIM_COMMIT, wote_commit=WOTE_COMMIT)
    for name, path in (("navsim", navsim_checkout), ("wote", wote_checkout)):
        if path is None:
            continue
        directory = Path(path).resolve()
        head = subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "--verify", "HEAD"], text=True).strip()
        if head != result[name + "_commit"]:
            raise ValueError(f"{name} checkout mismatch at {directory}, got {head}")
        result[name + "_checkout"] = dict(path=str(directory), head=head)
    return result


def clopper_pearson_upper(k, n):
    """One-sided 95% population limit. An empty subset has no estimate."""
    if not 0 <= k <= n or int(k) != k or int(n) != n:
        raise ValueError("Expected integer counts 0 <= k <= n")
    if not n:
        return None
    if k == n:
        return 1.
    if k == 0:
        return -math.expm1(math.log(.05) / n)
    try:
        from scipy.stats import beta
    except ImportError:
        # Invert I_(1-p)(n-k, k+1) = Pr[Bin(n,p) <= k] for integer counts.
        # Log probabilities avoid over/underflow in large cohorts.
        coeff = [math.lgamma(n+1) - math.lgamma(i+1) - math.lgamma(n-i+1)
                 for i in range(k+1)]
        lo, hi = 0., 1.
        for _ in range(60):
            p = (lo + hi) / 2
            if p in (lo, hi):
                break
            a, b = math.log(p), math.log1p(-p)
            if math.fsum(math.exp(c + i*a + (n-i)*b) for i, c in enumerate(coeff)) > .05:
                lo = p
            else:
                hi = p
        return hi
    return float(beta.ppf(.95, k+1, n-k))
