"""Inspect the B2 Linux CLI distribution without invoking a client or reading accounts.

This checks a particular local build and its embedded model. It does not verify
routing, effective configuration, successful inference or server behavior.
"""
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import pwd
import re

VERSION = "0.177.3"
MODEL = "gpt-6.2-sol"
AB_MODEL = "gpt-6.3-astra"
AB_EFFORT = "ultra"
AB_MODEL_SHA = "f018ebb6fe10a8083d7f69d6af7050b9ee318303f6704a3d3b575fb98888e4b6"
TARGET = "x86_64-unknown-linux-musl"
PINS = {
    "cli": "99202670099aab8856cd804db74b5398c44965763b3b36d368fe9a9f61d0d7fe",
    "real": "64e1e7e25161621c1730e0905117791f27b00094e9d5eacbd5f9a3124ccf986c",
    "router": "b66147b286929e54070c4443f4599f4135a7964fd49e815f3771ccd7c206268e",
    "account_router": "d3e20110e42ade28cde0a794fccb429d2c0c7a3b8bc20ab14d430ca34ba70ade",
    "quota": "76eb75f7494330d2d3772d0bfb554afeda0714c8fe5dace5e18057bd22ef267b",
    "node": "e5207b0c9f178fe6b5caf8f5bab550b9f589a3f8e0e802165340e8bbf7f90927",
    "entry": "f9b71b1aa583ce0044f5b064997068db96696706e1922eff0dd071e25d9e6004",
    "npm": "83a738b190b2ed688bcceafb558106a599bb13e41551231a7511bd13cf78d321",
    "linux_npm": "1fc1fc4f71cf9b713b10ea1262ebfb749a412b274e6217bfed9fb4cda50ef33b",
    "elf": "09896056e5ecc23fa753f5bc300cdde6bf0226f5d09aa2fe9f3e7271bfc72d5e",
}
MODEL_SHA = "07cce7379383c9aa0b83d92135181b752e3e73ed18bed41fa56086aa18224125"


def _require(ok, key):
    if not ok:
        raise ValueError(f"B2 static runtime mismatch: {key}")


def _check_file(path, key):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    _require(h.hexdigest() == PINS[key], key)


def _binding(model):
    if model == MODEL:
        return MODEL_SHA, "medium"
    if model == AB_MODEL:
        return AB_MODEL_SHA, AB_EFFORT
    raise ValueError("Model outside the registered experiments")


def _embedded_model(path, model=MODEL):
    expected, effort = _binding(model)
    marker = rb'\{\s*"slug"\s*:\s*"' + re.escape(model.encode()) + b'"'
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as src:
        _require(src[:4] == b"\x7fELF", "ELF header")
        starts = [m.start() for m in re.finditer(marker, src)]
        _require(len(starts) == 1, "unique bundled model")
        start = starts[0]
        item, _ = json.JSONDecoder().raw_decode(src[start:start+524288].decode(errors="replace"))
    raw = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    _require(sha256(raw).hexdigest() == expected, "bundled model")
    _require(item["slug"] == model and
             effort in {v["effort"] for v in item["supported_reasoning_levels"]}, effort)
    return item


def inspect_runtime(model=MODEL):
    expected, effort = _binding(model)
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    node = home / ".nvm/versions/node/v22.17.1"
    package = node / "lib/node_modules/@openai/codex"
    linux = package / "node_modules/@openai/codex-linux-x64"
    layout = linux / "vendor" / TARGET
    relay = home/"mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay"
    files = dict(cli=home/".local/bin/codex", real=home/".local/bin/codex-real",
                 router=relay/"codex_routed_bin.py", account_router=relay/"codex_account_router.py",
                 quota=relay/"codex_quota.py",
                 node=node/"bin/node", entry=package/"bin/codex.js", npm=package/"package.json",
                 linux_npm=linux/"package.json", elf=layout/"bin/codex")
    for key, path in files.items():
        _check_file(path, key)
    for key in ("cli", "real", "node", "elf"):
        _require(os.access(files[key], os.X_OK), "executable "+key)
    _require(f'export CODEX_REAL_BIN="{files["real"]}"' in files["cli"].read_text() and
             f'exec python3 "{files["router"]}" "$@"' in files["cli"].read_text(), "router path")
    _require(f'exec {files["node"]} {files["entry"]} "$@"' in files["real"].read_text(), "JS path")
    pkg = json.loads(files["npm"].read_text())
    platform = json.loads(files["linux_npm"].read_text())
    spec = json.loads((layout/"codex-package.json").read_text())
    _require(pkg["name"] == platform["name"] == "@openai/codex" and
             pkg["version"] == VERSION and pkg["bin"]["codex"] == "bin/codex.js", "npm")
    _require(platform["version"] == VERSION+"-linux-x64" and
             pkg["optionalDependencies"]["@openai/codex-linux-x64"] ==
             "npm:@openai/codex@"+platform["version"], "npm platform")
    _require((spec["layoutVersion"], spec["version"], spec["target"], spec["entrypoint"]) ==
             (1, VERSION, TARGET, "bin/codex"), "layout")
    item = _embedded_model(files["elf"], model)
    fields = ("prefer_websockets", "tool_mode", "shell_type", "apply_patch_tool_type",
              "experimental_supported_tools", "supports_search_tool", "multi_agent_version",
              "node_repl_disabled")
    return dict(version=VERSION, node="22.17.1", model=model, **{effort+"_supported": True},
                bundled_defaults={key: item[key] for key in fields}, digests=dict(PINS),
                model_sha256=expected, mode="static_only", effective_runtime_verified=False)


if __name__ == "__main__":
    print(json.dumps(inspect_runtime(), indent=2))
