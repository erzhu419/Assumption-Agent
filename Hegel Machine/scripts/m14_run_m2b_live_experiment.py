#!/usr/bin/env python3
"""Qualify the M2-B transport offline, run one authorized stage, or merge both stages."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
_HEGEL = Path(__file__).resolve().parents[1]
_ROOT = _HEGEL.parent
sys.path.insert(0, str(_HEGEL / "src"))

from hegel_machine.cognition import m14_m1_runner as baseline
from hegel_machine.cognition import m14_m2b_live_adapter as live
from hegel_machine.cognition.m14_contracts import assert_live_llm_allowed
from hegel_machine.cognition.m14_m1_lean_runner import assert_zero_live_dispatch
from hegel_machine.cognition.m14_m2b_families import M2B_FAMILY_IDS

_QUALIFIED = "7a2a5b0fe3d4e7701ef2766dbe3b6ceb2f3d5df0"


def _check_protected_files():
    """Derive the inventory from the qualified commits, including missing local files."""
    _, frozen, g0, _ = baseline._baseline_paths()
    additions = set(baseline._git(
        "diff-tree", "--no-commit-id", "-r", "--name-only", baseline._G0, _QUALIFIED,
        "--", _HEGEL.name,
    ).decode().splitlines())
    protected = frozen | g0 | additions
    if (len(frozen), len(g0), len(additions), len(protected)) != (66, 20, 29, 115):
        raise RuntimeError("Incomplete M2-B protected inventory")
    for name in sorted(protected):
        path = _ROOT / name
        if (path.resolve() != path or not path.is_file() or
                path.read_bytes() != baseline._git("cat-file", "blob", f"{_QUALIFIED}:{name}")):
            raise RuntimeError(f"Changed or missing M2-B input {name}")
    print(f"Protected files verified {len(protected)}/115 at {_QUALIFIED}")


def _dry_run():
    """Verify the pinned launcher offline with no provider account mounted."""
    pins = live.zero_live_preflight()
    inventory = json.loads((_HEGEL / "docs/architecture/M14_M2B_FAMILY_INVENTORY.json").read_bytes())
    if (pins["host_pins"] != inventory["verified_host_pins"] or
            pins["M14_ALLOW_LIVE_LLM"] != "0" or type(pins["experimental_dispatches"]) is not int or
            pins["experimental_dispatches"] != 0 or tuple(inventory["families"]) != M2B_FAMILY_IDS):
        raise RuntimeError("Verifier preflight or M2-B inventory mismatch")
    print(pins["host_pins"]["lean_version"])
    live.check_cli_runtime()
    cli = Path(live.DEFAULT_LIVE_CLI_BIN)
    if cli.is_symlink() or not cli.is_file() or not os.access(cli, os.X_OK):
        raise RuntimeError(f"Missing or invalid provider launcher {cli}")
    version = subprocess.check_output(["/usr/bin/bwrap", "--version"], text=True, timeout=5).strip()
    if not version.startswith("bubblewrap "):
        raise RuntimeError("Unexpected bubblewrap version response")
    print(version, cli, "launcher SHA-256", sha256(cli.read_bytes()).hexdigest())
    argv = ["/usr/bin/bwrap", "--ro-bind", "/", "/", "--unshare-pid", "--unshare-net", "--cap-drop", "ALL"]
    for path in live.CLI_TMPFS_PATHS:
        argv += ["--tmpfs", str(path)]
    argv += ["--dev", "/dev", "--proc", "/proc", "--die-with-parent", "--new-session",
             "--", str(cli), "--version"]
    env = dict(PATH="/usr/bin:/bin", HOME=str(live._HOME), LANG="C.UTF-8",
               M14_ALLOW_LIVE_LLM="0", PYTHONDONTWRITEBYTECODE="1")
    cli_version = subprocess.check_output(argv, cwd="/", env=env, text=True, timeout=10).rstrip()
    if not cli_version.startswith("codex-cli "):
        raise RuntimeError("Unexpected codex-real version response")
    print(cli_version)
    audit = live.run_live_transport_canary_audit()
    if set(audit) != set(M2B_FAMILY_IDS) or any(row["all_pass"] is not True for row in audit.values()):
        raise RuntimeError("Incomplete M2-B transport canary audit")
    print(f"Transport canary audit {len(audit)}/8")
    for name, digests in (("framing", live.FRAMING_SHA256), ("schema", live.SCHEMA_SHA256)):
        for mode, digest in sorted(digests.items()):
            print(mode, name, "SHA-256", digest)
    assert_zero_live_dispatch()
    print("READY_FOR_AUTHORIZATION (LIVE_CALLS=0)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("dry-run", "live", "merge-and-summarize"),
                        default="dry-run")
    parser.add_argument("--stage", choices=tuple(live.STAGE_FAMILIES))
    parser.add_argument("--auth-grant", type=Path)
    parser.add_argument("--smoke-dir", type=Path)
    parser.add_argument("--remaining-dir", type=Path)
    parser.add_argument("--expected-smoke-sha256", help="Independently recorded smoke manifest SHA-256")
    parser.add_argument("--expected-remaining-grant-sha256", help="Independently recorded continuation grant SHA-256")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        parser.error("M2-B requires PYTHONDONTWRITEBYTECODE=1")
    if args.mode != "merge-and-summarize" and (args.expected_smoke_sha256 is not None
                                               or args.expected_remaining_grant_sha256 is not None):
        parser.error("External archive pins require --mode merge-and-summarize")

    if args.mode == "live":
        if not (args.stage and args.auth_grant and args.output_dir):
            parser.error("live requires --stage, --auth-grant and --output-dir")
        assert_live_llm_allowed()
        expected = os.environ.get("M14_LIVE_AUTH_GRANT_SHA256")
        if not expected:
            parser.error("live requires M14_LIVE_AUTH_GRANT_SHA256")
        grant = live.validate_authorization_grant(args.auth_grant, expected, repo_root=_ROOT)
        if grant.stage != args.stage:
            parser.error("Requested stage differs from the approved grant")
        _check_protected_files()
        archive = live.run_live_stage(grant, args.output_dir)
        print("Stage archive", args.output_dir)
        if args.stage == "smoke_f1_f2":
            passed = archive["summary"]["pause_gate_passed"] is True
            print("Mandatory pause. Inspection passed" if passed else "Mandatory pause. Inspection failed")
            return 0 if passed else 1
        return 0

    if os.environ.get("M14_ALLOW_LIVE_LLM") != "0":
        parser.error(f"{args.mode} requires M14_ALLOW_LIVE_LLM=0")
    assert_zero_live_dispatch()
    _check_protected_files()
    if args.mode == "dry-run":
        _dry_run()
        return 0
    if not (args.smoke_dir and args.remaining_dir and args.output_dir):
        parser.error("merge-and-summarize requires --smoke-dir, --remaining-dir and --output-dir")
    campaign = live.merge_smoke_and_remaining_campaigns(
        live.read_live_archive(args.smoke_dir), live.read_live_archive(args.remaining_dir),
        expected_smoke_manifest_sha256=args.expected_smoke_sha256,
        expected_remaining_grant_sha256=args.expected_remaining_grant_sha256)
    summary = live.summarize_m2b_live_campaign(campaign, stage="full_n8")
    assert_zero_live_dispatch()
    live.write_live_archive(args.output_dir, campaign, summary)
    print("Merged N = 8 archive", args.output_dir, "(LIVE_CALLS=0)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"M2-B stopped. {exc}") from exc
