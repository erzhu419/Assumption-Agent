#!/usr/bin/env python3
"""Execute G0 offline and index actual pytest reports. Run from the repository root."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
HEGEL = ROOT / "Hegel Machine"
BASE = "a090356fe62581f48fe51b274d1df0aaa63bb7c8"
MANIFEST = HEGEL / "docs/architecture/M14_MARCH_MANIFEST.json"
OUTPUT = HEGEL / "docs/evidence/m14_g0/evidence_manifest.json"
ARCHIVAL = ("tests/test_u5_stage_ab_protocol_and_cpu.py::"
            "test_u5_cohort_manifest_reconciles_frozen_live_ledgers")
V1 = """tests/test_m11_core_theory_evolution.py tests/test_m11_os_isolation.py
tests/test_m12_revision_policy.py tests/test_u4_core_contracts.py tests/test_u4_benchmark_worlds.py
tests/test_u5_stage_ab_protocol_and_cpu.py tests/test_u5_stage_c_context_and_regex.py""".split()
FROZEN = [
    "Hegel Machine/src/hegel_machine/cognition/m1[123]_*.py",
    "Hegel Machine/tests/test_m1[123]_*", "Hegel Machine/tests/test_u[45]_*",
    "Hegel Machine/docs/evidence/m13_m2d_*", str(MANIFEST.relative_to(ROOT)),
]
FAMILIES = (
    "Scope and premise status", "Target and trust replay", "Body and environment sensitivity",
    "Dependency churn", "Independent publication oracle", "Replacement semantics",
    "Demand, alternate routes and budgets", "Privacy and economics", "Transactions and recovery",
    "Frozen integrity and zero dispatch",
)


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen_audit():
    manifest_path = str(MANIFEST.relative_to(ROOT))
    require(git("show", f"{BASE}:{manifest_path}") == MANIFEST.read_bytes(), "Changed manifest")
    locked = json.loads(MANIFEST.read_bytes())
    modules = locked["frozen_cognition_modules_sha256"]
    require(len(modules) == 18, "Frozen inventory size")
    for path, expected in modules.items():
        require(fingerprint(ROOT / path) == expected, f"Modified module {path}")
    for path, entry in locked["reviewed_documents"].items():
        source = ROOT / path
        require(fingerprint(source) == entry["sha256"] and source.stat().st_size == entry["bytes"],
                f"Architecture document mismatch {path}")
        if "mirrored_to" in entry:
            require(source.read_bytes() == (ROOT / entry["mirrored_to"]).read_bytes(),
                    "Roadmap mirror differs")
    changed = git("diff", "--name-only", BASE, "--", *FROZEN).decode().splitlines()
    staged = git("diff", "--cached", "--name-only", BASE, "--", *FROZEN).decode().splitlines()
    extra = git("ls-files", "--others", "--exclude-standard", "--", *FROZEN).decode().splitlines()
    require(not (changed or staged or extra), "Frozen diff detected")
    files = git("ls-tree", "-r", "--name-only", BASE, "--", "Hegel Machine/docs/evidence").decode()
    evidence = {}
    for path in files.splitlines():
        if path.startswith("Hegel Machine/docs/evidence/m13_m2d_"):
            evidence[path] = fingerprint(ROOT / path)
            require(evidence[path] == sha256(git("show", f"{BASE}:{path}")).hexdigest(),
                    "Frozen evidence differs")
    require(evidence, "Empty evidence inventory")
    return dict(manifest_sha256=fingerprint(MANIFEST), module_sha256=modules,
                published_evidence_sha256=evidence, roadmap_mirror_matches=True,
                changed=changed, staged=staged, untracked=extra)


# Explicit metadata travels with the callable, including parametrized instances.
# The process audit hook observes actual launches even when a test patches _run.
_current = None
_receipts = {}


def evidence(family, *, fault=False):
    def tag(test):
        test.g0_family = family
        test.g0_fault = fault
        return test
    return tag


def observe(section, **facts):
    """Attach the assertions' measured inputs to the running pytest case."""
    if _current is not None:
        group = _current["observations"].setdefault(section, {})
        require(not group.keys() & facts.keys(), "Repeated observation")
        group.update(facts)


def _launch(event, args):
    if event == "subprocess.Popen" and _current is not None:
        executable, argv = args[:2]
        if executable == "/usr/bin/bwrap" and "/lean/bin/lean" in argv and "--stdin" in argv:
            _current["lean_invocations"] += 1


def pytest_configure(config):
    if os.environ.get("M14_OBSERVE_CASES"):
        sys.addaudithook(_launch)


def pytest_runtest_setup(item):
    global _current
    if os.environ.get("M14_OBSERVE_CASES"):
        from hegel_machine.cognition.m14_journal import dispatch_snapshot
        _current = dict(family=item.obj.g0_family, fault_injection=item.obj.g0_fault,
                        lean_invocations=0, observations={}, start=dispatch_snapshot())


def pytest_runtest_logfinish(nodeid):
    global _current
    if _current is not None:
        from hegel_machine.cognition.m14_journal import dispatch_snapshot
        start = _current.pop("start")
        _current["dispatch"] = {k: v - start[k] for k, v in dispatch_snapshot().items()}
        _current["category"] = ("crash_fault_mocks" if _current["fault_injection"] else
                                "real_lean_4_15_bwrap" if _current["lean_invocations"] else
                                "python_adapters")
        require(nodeid not in _receipts, "Duplicate test receipt")
        _receipts[nodeid] = _current
        _current = None


# Loaded in each fresh pytest process via PYTEST_PLUGINS. Record node IDs verbatim,
# including parametrization and the single explicitly deselected archival test.
def pytest_terminal_summary(terminalreporter):
    path = os.environ.get("M14_PYTEST_REPORT")
    if not path:
        return
    stats = terminalreporter.stats
    reports = [(r.nodeid, key) for key in (
        "passed", "failed", "skipped", "xfailed", "xpassed", "error", "deselected")
               for r in stats.get(key, ())]
    from hegel_machine.cognition.m14_journal import dispatch_snapshot
    Path(path).write_text(json.dumps(dict(reports=reports, warnings=len(stats.get("warnings", ())),
                                          receipts=_receipts, dispatch=dispatch_snapshot())))


def run_suite(name, selection, expected=None, deselect=None, *, observe_cases=False):
    args = ["-p", "no:cacheprovider", "-W", "error", "-q", *selection]
    if deselect:
        args.append("--deselect=" + deselect)
    print(f"Running {name}", flush=True)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "results.json"
        env = dict(os.environ, PYTHONPATH="src:scripts", M14_ALLOW_LIVE_LLM="0",
                   M14_PYTEST_REPORT=str(path), PYTEST_PLUGINS="m14_run_g0_manifest",
                   M14_OBSERVE_CASES="1" if observe_cases else "", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-m", "pytest", *args], cwd=HEGEL, env=env, check=True)
        data = json.loads(path.read_bytes())
    results = dict(data["reports"])
    counts = Counter(results.values())
    require(len(results) == len(data["reports"]) and counts["passed"] > 0, "Duplicate or absent tests")
    require(not data["warnings"] and set(counts) <= {"passed", "deselected"}, "Non-pass in " + name)
    require([k for k, v in results.items() if v == "deselected"] == ([deselect] if deselect else []),
            "Unexpected deselection")
    require(expected is None or counts["passed"] == expected, f"Wrong count for {name}")
    if observe_cases:
        require(results.keys() == data["receipts"].keys(), "Missing runtime receipt")
        for key, count in data["dispatch"].items():
            require(sum(r["dispatch"][key] for r in data["receipts"].values()) == count,
                    "Unattributed dispatch activity")
    print(f"{name} passed {counts['passed']}, deselected {counts['deselected']}, warnings 0", flush=True)
    return dict(command=["python3", "-m", "pytest", *args], passed=counts["passed"],
                deselected=counts["deselected"], skipped=counts["skipped"], warnings=data["warnings"],
                outcomes=results, receipts=data["receipts"], dispatch=data["dispatch"])


def collect_observations(receipts):
    checks = {}
    for receipt in receipts:
        for section, facts in receipt["observations"].items():
            group = checks.setdefault(section, {})
            require(not group.keys() & facts.keys(), "Duplicate semantic result")
            group.update(facts)
    return checks


def count_dispatches(suites, host):
    count = host["experimental_dispatches"] + sum(
        suite["dispatch"]["experimental_dispatches"] for suite in suites.values())
    require(count == 0, "Live experiment dispatch detected")
    return count


def source_hashes():
    files = [*HEGEL.glob("src/hegel_machine/cognition/m14_*.py"),
             HEGEL / "src/hegel_machine/cognition/lean/BprrV2.lean",
             *HEGEL.glob("tests/test_m14_*.py"), Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): fingerprint(p) for p in files}


def run():
    os.environ["M14_ALLOW_LIVE_LLM"] = "0"
    from hegel_machine.cognition.m14_lean_kernel import host_preflight
    from hegel_machine.cognition.m14_evsi_policy import V_LOCAL
    from hegel_machine.cognition.m14_journal import dispatch_snapshot
    import pytest

    archive = "workflow/04_pilots/stage1_live_tune_4ea3b198e"
    require((ROOT / archive / "summary.json").is_file() and (ROOT / archive / "attempts").is_dir(),
            f"Missing original offline Stage 1 proposals at {archive}")
    initial = source_hashes()
    print("Verifying pinned Lean and Mathlib", flush=True)
    host = host_preflight()
    host.update(python=sys.version.split()[0], pytest=pytest.__version__)
    pins = json.loads(MANIFEST.read_bytes())["toolchain_pins"]
    require(host["python"] == pins["python_version"] and host["pytest"] == pins["pytest_version"],
            "Unexpected Python or pytest version")
    require(host["lean_version"] == pins["lean_version_string"], "Unexpected Lean runtime")
    frozen = frozen_audit()
    suites = {}
    kernel = "tests/test_m14_g0_lean_kernel.py"
    others = sorted(str(p.relative_to(HEGEL)) for p in HEGEL.glob("tests/test_m14_*.py")
                    if str(p.relative_to(HEGEL)) != kernel)
    suites["wave1"] = run_suite("Wave 1", [kernel], observe_cases=True)
    suites["wave2"] = run_suite("Wave 2", others, observe_cases=True)
    suites["m2c_m2d"] = run_suite("M2c and M2d", [
        "tests/test_m13_m2c_core_integrity.py", "tests/test_m13_m2d_qualification.py"], 211)
    all_m13 = sorted(str(path.relative_to(HEGEL)) for path in (HEGEL / "tests").glob("test_m13_*.py"))
    require(len(all_m13) == 10, "Unexpected M13 file selection")
    suites["all_m13"] = run_suite("All M13", all_m13, 411)
    suites["all_m13"]["stage1_offline_replay"] = {
        "archive": archive, "summary_sha256": fingerprint(ROOT / archive / "summary.json"),
        "nodeid": "tests/test_m13_stage1_pilot_contracts.py::test_saved_stage1_proposals_offline_replay",
    }
    suites["public_v1"] = run_suite("Public V1", V1, 191, ARCHIVAL)
    suites["public_v1"]["archival_exclusion"] = {
        "nodeid": ARCHIVAL, "reason": "Pre-Stage-F raw receipts and local SHA256SUMS.txt are outside Git."}
    require(frozen == frozen_audit(), "Frozen inventory changed during G0")
    families = {str(i): dict(name=name, tests={}) for i, name in enumerate(FAMILIES, 1)}
    categories = {"real_lean_4_15_bwrap": [], "python_adapters": [], "crash_fault_mocks": [],
                  "frozen_regression_suites": ["m2c_m2d", "all_m13", "public_v1"]}
    for wave in ("wave1", "wave2"):
        for node, outcome in suites[wave]["outcomes"].items():
            case = suites[wave]["receipts"][node]
            number, category = case["family"], case["category"]
            categories[category].append(node)
            families[str(number)]["tests"][node] = outcome
    require(all(f["tests"] for f in families.values()), "Incomplete adversarial matrix")
    families["10"]["frozen_suites"] = categories["frozen_regression_suites"]
    require(initial == source_hashes(), "M14 sources changed during G0")
    checks = collect_observations(case for suite in suites.values() for case in suite["receipts"].values())
    require({"A", "B"} == checks.get("And.rec", {}).keys(), "Missing stored-term evidence")
    prime = checks.get("Nat.not_prime_of_dvd_of_ne", {})
    require({"clean_repair", "mandatory_clients", "certified_counterexample", "sampled_only",
             "zero_dividend", "conclusion_echo", "indirect_alias", "singleton", "contradiction",
             "finite_disjunction", "decorative_application", "last_client"} <= prime.keys(),
            "Missing repair evidence")
    report = dict(schema="m14_g0_v2.1", released_commit=BASE, ruling="GO_M0",
                  scope="Offline M0 execution only. Tier-1 audit and Neon verification remain separate.",
                  M14_ALLOW_LIVE_LLM=os.environ["M14_ALLOW_LIVE_LLM"], local_proxy=V_LOCAL,
                  experimental_dispatches=count_dispatches(suites, dispatch_snapshot()),
                  dispatch_policy="No live client. Economic and crash fixtures simulate call costs.",
                  same_host_mirror="Protects against worktree loss only.",
                  semantic_checks=checks,
                  host_preflight=host, frozen_audit=frozen, suites=suites,
                  families=families, evidence_categories=categories,
                  source_sha256=initial)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(OUTPUT, fingerprint(OUTPUT), flush=True)


if __name__ == "__main__":
    run()
