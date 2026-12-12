"""Build fresh Lean modules from the frozen R10 proof."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from .temporal_lemma import LEAN, LEAN_ENV
from .cancellation_transfer import LAW, TRANSFER, assemble, NAMES

THEORY = Path(__file__).parent / "lean/Spectrum.lean"
OLD = "84b74947d8b1cbd449a824d27ed9170305102fa49487a224eed58f41ee7842cb"
STANDARD = {"Classical.choice", "propext", "Quot.sound"}


def digest(text):
    return sha256(text.encode()).hexdigest()


def foundation():
    src = assemble(LAW.read_text(), TRANSFER.read_text())[0]
    if digest(src) != OLD:
        raise ValueError("R10 changed")
    return src


def check(out, names):
    pattern = r"'([\w.]+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)"
    found = {}
    for key, axes in re.findall(pattern, out):
        if key in found:
            raise ValueError("duplicate verification output")
        found[key] = sorted({s.strip() for s in axes.split(",") if s.strip()})
    if (not set(names) <= found.keys() or "sorryAx" in out
            or any(set(v)-STANDARD for v in found.values())):
        raise ValueError(f"unexpected verification output: {out[-1200:]}")
    return {k: found[k] for k in names}


def compile_text(tmp, text, module=None, timeout=55):
    if module and not re.fullmatch("[A-Z][A-Za-z0-9]*", module):
        raise ValueError("invalid module name")
    libs = sorted((LEAN_ENV/".lake/packages").glob("*/.lake/build/lib"))
    cmd = [str(LEAN), "-j2"]
    if module:
        path = tmp/(module+".lean")
        path.write_text(text)
        cmd.extend(["-o", module+".olean", path.name])
    else:
        cmd.append("--stdin")
    start = monotonic()
    p = subprocess.run(cmd, input=None if module else text, cwd=tmp, timeout=timeout,
                       env={**os.environ, "LEAN_PATH": os.pathsep.join(map(str, [tmp, *libs]))},
                       text=True, capture_output=True)
    output = p.stdout+p.stderr
    if p.returncode or re.search(r"error:|sorryAx|uses .sorry.|panic|heartbeats|timed out", output, re.I):
        raise RuntimeError(output[-3600:])
    return output, monotonic()-start


def build(tmp, dest=None):
    src = foundation()
    out, sec = compile_text(tmp, src, "RelayFourier")
    report = dict(source=digest(src), seconds=sec, axioms=check(out, NAMES))
    theory = THEORY.read_text()
    names = re.findall(r"^#print axioms (Spectrum\.\w+)$", theory, re.M)
    if set(names) != {"Spectrum." + n for n in (
        "criterion", "value", "zero_value_iff", "empty", "signed", "singular", "cancelled"
    )}:
        raise ValueError("missing expected checks")
    result, dt = compile_text(tmp, theory, "RelaySpectrum")
    report.update(theory=digest(theory), theory_seconds=dt, verified=check(result, names))
    if dest:
        (dest/"kernel.txt").write_text(result)
        (dest/"proof.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        print(json.dumps(build(Path(d), Path(sys.argv[1]))))
