"""Scripted paired integration and restart check. No CLI, Lean or outcome observations."""
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import checkpoint as cp, paired, runner as r


def _verify(*args):
    return r.LeanVerifyResult(False, False, [dict(category="unknown_ident", line=4, col=8,
        message="unknown identifier 'Fixture.missing'")], 0, "unknown")


def run():
    rows, spec = paired.load()
    if spec != paired.build_manifest():
        raise ValueError("Historical regeneration differs")
    prompts = []
    write = cp.save

    def respond(prompt, *, effort):
        prompts.append(prompt)
        return r.LLMResponse("exact Fixture.missing", dict.fromkeys(r.USAGE_KEYS, 0), 0.0)

    def interrupt(path, record):
        write(path, record)
        if "pending_turn" not in record and "received" not in record:
            raise InterruptedError("scripted receipt boundary")

    def simulate(directory):
        with patch.object(paired, "LIVE_DIR", directory):
            return r.run_experiment(mode="live", out_dir=directory, paired_panel=True)

    with TemporaryDirectory() as temp, ExitStack() as scope:
        root = Path(temp)
        clean, resume = root/"scripted", root/"restart"
        scope.enter_context(patch.object(r, "live_response", new=respond))
        scope.enter_context(patch.object(r, "verify_proof", new=_verify))
        scope.enter_context(patch.object(r, "validate_cli_pin", return_value="fixture"))
        scope.enter_context(patch.object(paired, "require_review", return_value="fixture"))
        scope.enter_context(patch.object(r.lean_preflight, "preflight", return_value="fixture"))
        summary = simulate(clean)
        golden = list(prompts)
        prompts.clear()
        if len(golden) != 160:
            raise ValueError("Wrong invocation count")
        sizes = []
        for i, target in enumerate(spec["targets"]):
            twin = {arm: golden[8*i+4*j:8*i+4*j+4] for j, arm in enumerate(target["order"])}
            a, b = (twin[arm] for arm in paired.ARMS)
            if a[0] + target["line"] != b[0] or a[1:] != b[1:]:
                raise ValueError("Prompt contrast drift")
            if target["line"]:
                sizes.append(len(target["line"].encode()))
        # Resume once per completed turn. Pending calls are a separate refusal test.
        with patch.object(cp, "save", new=interrupt):
            for cut in range(1, 161):
                try:
                    simulate(resume)
                except InterruptedError:
                    if prompts != golden[:cut]:
                        raise ValueError(f"Non-prefix at cut {cut}")
                else:
                    raise ValueError(f"Expected one more call at cut {cut}")
        if simulate(resume) != summary or simulate(resume) != summary or prompts != golden:
            raise ValueError("Resume changed summary or issued extra call")
        for path in clean.iterdir():
            if (resume/path.name).read_bytes() != path.read_bytes():
                raise ValueError(f"Recovery artifact differs: {path.name}")
    return dict(pairs=len(rows), changed_first=len(sizes), identical_first=len(rows)-len(sizes),
                added_bytes=sum(sizes), largest_addition=max(sizes), matched_later=len(rows)*3,
                interruptions=160, completed_reopens=2, regenerated_design=cp.digest(spec),
                protocol=summary["protocol_sha256"], disk_mismatches=0,
                model_calls=0, kernel_calls=0, fixture_only=True)


if __name__ == "__main__":
    result = run()
    cp.write_json(Path(sys.argv[1]), result)
    print(result)
