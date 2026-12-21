"""Seal the four offline T0 priors from a keyed Gate 0A panel and detection cache.

Optional G5a/G5b inputs are JSON or JSONL records keyed by record_id, or
directories containing 1b.jsonl and ground.jsonl respectively. Only records
matching evaluated train windows contribute evidence. The default proposer
is deterministic and never invokes Codex.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hegel_contingency import firewall, offline_synthesis, tree_proposer
from hegel_contingency.locus_features import FrameDetections
from hegel_contingency.receipts import canonical_digest


MODEL = "gpt-6.3-astra"
ARMS = ("video", "permuted", "text_only", "empty")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-panel", type=Path, required=True)
    parser.add_argument("--causal-dets", type=Path, required=True)
    parser.add_argument("--g5a", type=Path)
    parser.add_argument("--g5b", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--proposer-backend", choices=("deterministic", "codex_cli"),
                        default="deterministic")
    parser.add_argument("--library-version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-clusters", type=int, default=3)
    parser.add_argument("--min-group-support", type=int, default=30)
    return parser.parse_args(argv)


def _codex_cli(prompt: str) -> str:
    """Use a fresh tool-free session per proposal. No repository or arm history."""
    command = ["codex", "exec", "-m", MODEL, "--sandbox", "read-only", "--ephemeral",
               "--skip-git-repo-check", "--ignore-user-config", "--json",
               "-c", 'approval_policy="never"', "-c", "project_doc_max_bytes=0",
               "-c", 'web_search="disabled"', "-c", "mcp_servers={}", "-c", "plugins={}",
               "--enable", "skip_host_skill_discovery",
               "-c", 'developer_instructions="Return only the requested JSON. Use no tools."']
    for feature in ("shell_tool", "shell_snapshot", "unified_exec", "code_mode", "apps",
                    "plugins", "remote_plugin", "browser_use", "computer_use", "view_image",
                    "memories", "multi_agent", "multi_agent_v2", "tool_suggest", "sleep_tool"):
        command.extend(("--disable", feature))
    with TemporaryDirectory(prefix="hc-t0-") as work:
        env = {k: v for k, v in os.environ.items() if k not in (
            "GIT_DIR", "GIT_WORK_TREE", "OLDPWD", "PYTHONPATH", "PYTHONSTARTUP", "CODEX_THREAD_ID")}
        env["PWD"] = work
        result = subprocess.run([*command, "-"], cwd=work, env=env, input=prompt, text=True,
                                capture_output=True, check=True, timeout=600)
    messages = []
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if event.get("model", MODEL) != MODEL or event["type"] in ("error", "turn.failed"):
            raise ValueError("Codex failed or returned an unexpected model")
        item = event.get("item")
        if item and item["type"] not in ("agent_message", "reasoning"):
            raise ValueError("unexpected tool activity in offline proposer")
        if event["type"] == "item.completed" and item["type"] == "agent_message":
            messages.append(item["text"])
    if not messages:
        raise ValueError("missing Codex proposal")
    # Feed the entire answer to the strict single-object parser. Never rescue
    # the final patch from a malformed multi-message response.
    return "\n".join(messages)


def _records(path):
    firewall.assert_no_forbidden_eval_path(path)
    with path.open(encoding="utf8") as stream:
        if path.suffix == ".json":
            payload = json.load(stream)
            if isinstance(payload, dict):
                payload = payload.get("rows", payload.get("records", [payload]))
            yield from payload
        else:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _attach_narratives(rows, source, path, filename):
    """Join source annotations only through a verified, unambiguous train record."""
    train = {}
    for row in rows:
        rid = row.get("record_id")
        lineage = (row.get("split_group"), row.get("event_id"))
        if (row.get("split") != "train"
                or not all(isinstance(x, str) and x.strip() for x in (rid, *lineage))
                or train.setdefault(rid, lineage) != lineage):
            raise ValueError("invalid train record lineage")
    paths = sorted(path.rglob(filename)) if path.is_dir() else [path]
    if not paths:
        raise ValueError(f"no {filename} under {path}")
    evidence = {}
    for file in paths:
        for item in _records(file):
            rid = item.get("record_id")
            if rid not in train:
                continue
            for key, expected in zip(("split_group", "event_id"), train[rid]):
                # Ground annotations may carry null lineage. The G5a ledger
                # supplies the original record binding and must still agree.
                if source == "g5a" and item.get(key) is None:
                    raise ValueError(f"{source} missing {key}")
                if item.get(key) is not None and item[key] != expected:
                    raise ValueError(f"{source} {key} disagrees with train panel")
            # The historical 1b split predates Gate 0A's video components.
            # It must never select records or become part of the evidence seal.
            annotation = dict(item)
            if source == "g5a":
                annotation.pop("split", None)
            evidence.setdefault(rid, []).append(annotation)
    for row in rows:
        if row["record_id"] in evidence:
            row.setdefault("source_evidence", {})[source] = evidence[row["record_id"]]


def _window(row):
    if "video_key" in row:
        return offline_synthesis.physical_window(row["video_key"], row["t_decision"])
    return row["record_id"], row["t_decision"], row["event_id"], row["split_group"]


def _train_rows(args, panel):
    panel = list(panel)
    offline_synthesis.lineage_components(panel)
    train = []
    labels = defaultdict(list)
    wanted, window_keys = defaultdict(list), {}
    fields = ("record_id", "t_decision", "split", "split_group", "event_id", "pair_id",
              "partition_root", "repost_component", "repost_component_id", "proposer_id",
              "control_id", "window_id", "y", "detection_key")
    for row, video in zip(panel, offline_synthesis.physical_video_keys(panel), strict=True):
        if row["split"] != "train":
            continue
        status = row.get("status", "evaluated")
        if status in ("pts_rejected", "smoke_excluded"):
            continue
        key = row.get("detection_key")
        if status != "evaluated" or not isinstance(key, str) or not key.strip():
            raise ValueError("missing evaluated detection_key. Regenerate the Gate 0A panel")
        member = {field: row[field] for field in fields if field in row}
        if video is not None:
            member["video_key"] = video
        # Before gate0a/2, different record IDs could have separate cache
        # entries for the same frames. Check their contents after the join.
        record_window = (row["record_id"], row["t_decision"])
        if window_keys.setdefault(record_window, key) != key:
            raise ValueError("multiple detection_keys for one train window")
        if wanted[key]:
            owner = wanted[key][0]
            if _window(owner) != _window(member) or owner["y"] != member["y"]:
                raise ValueError("one detection_key identifies conflicting windows")
        wanted[key].append(member)
        labels[row["pair_id"]].append(row["y"])
        train.append(member)
    if not train:
        raise ValueError("no evaluated train windows")
    if any(sorted(pair) != [0, 1] for pair in labels.values()):
        raise ValueError("expected a case and a control for each evaluated train pair")

    # Match by cache identity only. Reused controls keep all their pair links.
    frames = {}
    for item in _records(args.causal_dets):
        key = item["key"]
        if key not in wanted:
            continue
        if key in frames:
            raise ValueError("duplicate train detection_key in causal cache")
        identity = ("record_id", "event_id", "split_group", "split", "video_key")
        if item.get("video_key") is not None:
            # Earlier caches stored integer episodes rather than ep:N.
            video, = offline_synthesis.physical_video_keys([{"video_key": item["video_key"]}])
            if video is None:
                raise ValueError("invalid causal cache video_key")
            item = dict(item, video_key=video)
        if not any(all(item[k] == row.get(k) for k in identity if k in item) for row in wanted[key]):
            raise ValueError("causal cache identity disagrees with train panel")
        if "t_decision" in item:
            owner = wanted[key][0]
            if _window(dict(owner, t_decision=item["t_decision"])) != _window(owner):
                raise ValueError("causal cache t_decision disagrees with train panel")
        frames[key] = tuple(FrameDetections.from_dict(f) for f in item["frames"])
        if [f.frame_index for f in frames[key]] != list(range(16)):
            raise ValueError("invalid cached frame sequence")
    if wanted.keys() != frames.keys():
        raise ValueError("missing train detection_key in causal cache")
    windows = {}
    for row in train:
        entry = (row["y"], frames[row["detection_key"]])
        shared = windows.setdefault(_window(row), entry)
        if entry != shared:
            raise ValueError("conflicting data for a reused window")
        row["frames"] = shared[1]
    if args.g5a:
        _attach_narratives(train, "g5a", args.g5a, "1b.jsonl")
    if args.g5b:
        _attach_narratives(train, "g5b", args.g5b, "ground.jsonl")
    return train


def _encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def main(argv=None):
    args = parse_args(argv)
    names = [f"t0_{arm}.json" for arm in (*ARMS, "evidence_ledger", "provenance")]
    for path in (args.matched_panel, args.causal_dets, args.g5a, args.g5b, args.out_dir):
        if path is not None:
            firewall.assert_no_forbidden_eval_path(path)
    for name in names:
        firewall.assert_no_forbidden_eval_path(args.out_dir / name)

    panel = json.loads(args.matched_panel.read_text(encoding="utf8"))
    settings = ("lead_s", "guard_s", "caliper_s", "reuse_cap", "legacy_match_context",
                "match_context", "full_exclusion_followup", "quiet_followup_s")
    matching = {k: panel[k] for k in settings if k in panel}
    if matching.get("legacy_match_context") or "scene_mechanism" in matching.get("match_context", ()):
        matching["analysis"] = "historical_sensitivity"
    train = _train_rows(args, panel["rows"])
    narrative_records = {
        source: len({r["record_id"] for r in train if source in r.get("source_evidence", {})})
        for source in ("g5a", "g5b")
    }
    backend = dict(llm_callable=_codex_cli, model_id=MODEL) if args.proposer_backend == "codex_cli" else {}
    video, ledger, provenance = offline_synthesis.synthesize_t0_video(
        train, tree_proposer.SchemeAProposer(**backend), n_clusters=args.n_clusters,
        seed=args.seed, min_group_support=args.min_group_support, library_version=args.library_version)
    text = tree_proposer.SchemeAProposer(**backend)
    trees = dict(video=video, permuted=offline_synthesis.synthesize_t0_permuted(video, seed=args.seed),
                 text_only=offline_synthesis.synthesize_t0_text_only(text, library_version=args.library_version),
                 empty=offline_synthesis.synthesize_t0_empty(library_version=args.library_version))
    for tree in trees.values():
        tree_proposer.compile_tree(tree, offline=True, library_version=args.library_version)
    artifacts = {f"t0_{arm}.json": _encode(tree) for arm, tree in trees.items()}
    artifacts["t0_evidence_ledger.json"] = _encode([asdict(entry) for entry in ledger])
    provenance.update(matching=matching, narrative_train_records=narrative_records,
                      proposer_backend=args.proposer_backend, text_only_proposals=text.provenance,
                      tree_digests={arm: tree_proposer.tree_digest(tree) for arm, tree in trees.items()},
                      artifact_sha256={k: sha256(v).hexdigest() for k, v in artifacts.items()})
    provenance["seal_digest"] = canonical_digest(provenance)
    artifacts["t0_provenance.json"] = _encode(provenance)

    # Stage all payloads first and publish the seal last.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir) as staging:
        for name, data in artifacts.items():
            (Path(staging) / name).write_bytes(data)
        for name in names:
            (Path(staging) / name).replace(args.out_dir / name)
    print(json.dumps(dict(out_dir=str(args.out_dir), seal_digest=provenance["seal_digest"])))


if __name__ == "__main__":
    main()
