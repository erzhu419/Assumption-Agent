"""Inject only archived responses into the actual runner. No model or kernel."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import runner
from .cli_client import LLMResponse
from .doctrine_tree import DoctrineTree
from .exposure_audit import audit
from .lean_verifier import LeanVerifyResult
from .temporal_lemma import ARMS, PILOT, digest, prepare


def replay(rows, arm, history, cut, saved):
    tree = DoctrineTree()
    states, prompts, records = [], [], []
    for i, (row, receipt) in enumerate(zip(rows, history, strict=True)):
        steps = receipt["attempts"]
        count = min(cut, len(steps))
        prior = None if not count else {**saved[i], "attempts": saved[i]["attempts"][:count]}
        issued = []
        index = count

        def respond(prompt, *, effort):
            nonlocal index
            if effort != "medium":
                raise ValueError("unexpected effort")
            item = steps[index]
            index += 1
            issued.append(sha256(prompt.encode()).hexdigest())
            return LLMResponse(item["response"], item["usage"], item["elapsed_sec"])

        def verify(header, statement, proof_body):
            item = steps[index-1]
            if (header, statement, proof_body) != (
                    row["header"], row["formal_statement"], item["proof_body"]):
                raise ValueError("historical script mismatch")
            return LeanVerifyResult(**item["verification"])

        with patch.object(runner, "live_response", new=respond):
            record = runner._run_arm(row, arm, "live", 4, "medium", tree, verify, saved=prior)
        if index != len(steps) or record["wormhole_priors"] != receipt["wormhole_priors"]:
            raise ValueError("incorrect replay")
        ids = [s["prompt_sha256"] for s in record["attempts"]]
        if issued != ids[count:]:
            raise ValueError("repeated or omitted attempt")
        for original, replayed in zip(steps, record["attempts"], strict=True):
            if any(original[key] != replayed[key] for key in original):
                raise ValueError("attempt changed")
        prompts.extend(ids)
        states.append(deepcopy(tree))
        records.append(record)
        cut -= count
    return prompts, states, records


def run():
    rows, _, _, hashes = prepare()
    evidence = audit()
    result = {}
    for arm in ARMS:
        history = []
        for i in range(1, 21):
            key = f"arm_{arm}/{i:03d}-{arm}.json"
            data = (PILOT/key).read_bytes()
            if digest(data) != hashes[key]:
                raise ValueError("receipt changed")
            history.append(json.loads(data))
        prompts, states, records = replay(rows, arm, history, 0, [])
        for cut in range(1, len(prompts)+1):
            after = replay(rows, arm, history, cut, records)
            if after != (prompts, states, records):
                raise ValueError(f"interruption changed trajectory at {arm} {cut}")
        result[arm] = dict(positions=len(prompts)+1, mismatches=0, tasks=len(rows),
                           prompt_hash=digest(json.dumps(prompts).encode()))
    if result["ha_hegel"]["prompt_hash"] != evidence["prompt_hash"]:
        raise ValueError("independent prompt reconstruction mismatch")
    return dict(legacy=evidence, repaired=result, model_calls=0,
                interpretation="Archived responses and verifier records only. No unlogged turns.")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.write_text(json.dumps(run(), indent=2))
