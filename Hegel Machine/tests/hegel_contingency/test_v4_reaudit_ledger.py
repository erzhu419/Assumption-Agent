"""Adversarial replay of Discover admissions and matched-budget comparisons."""
from dataclasses import replace
import json
import shutil

import pytest

from test_v4_carla_dev29_and_telemetry import design, screen
from hegel_contingency.receipts import EpisodeCouplingOutcome
from hegel_contingency.tree_promotion import DevEpisodeOutcome, compute_admitted_aulc
from hegel_contingency.tree_schema import EMPTY_TREE

loop = screen.loop


def _discover(tmp_path, monkeypatch, rounds):
    """Run the ledger writer and promotion gates with deterministic panel observations."""
    tree = dict(EMPTY_TREE, library_version="v2")
    init = loop._write(tmp_path / "input.json", tree)
    reference = loop._write(tmp_path / "references.json", {})
    out = tmp_path / "first"
    args = loop.parse_args(["--init-tree-json", str(init), "--manifest-v2", str(reference),
                            "--official-xmls", str(tmp_path / "routes.xml"), "--b0-b5-shard", str(reference),
                            "--out-dir", str(out), "--rounds", str(rounds), "--arm-name", out.name])
    manifest = design(1)
    root = loop.matrix._partition_roots(manifest, "discover")[0]
    panel = object.__new__(loop.DiscoverPanel)
    panel.out, panel.cost = out, 0
    panel.manifest_digest, panel.reference_digest = manifest["sha256"], loop._digest(reference)
    panel.seal_digests = dict(B0="0" * 64, B5="5" * 64)
    panel.stack = ("continuous_gap_delayed", dict(client="0.9.15", server="0.9.15"), {}, "f" * 40)
    panel.execution_options = ("predictive_v1", True)
    panel.b0 = [DevEpisodeOutcome(f"{root['root_id']}/{r}/exogenous", root["family_uid"], r, r in ("N", "R"))
                for r in loop.REGIMES]
    panel.b5, panel.b0_emg, panel.noncontact_failures = set(), None, set()
    panel.keys = {tuple(e.episode_id.split("/")) for e in panel.b0}
    panel.parent_coupling = {e.episode_id: EpisodeCouplingOutcome(True, True, 5, None, "applied_divergence")
                             for e in panel.b0}
    panel.last_trials, panel.emergency_coupling = {}, {}
    panel.diagnose = lambda *args: ([], [])

    def probe(stem, tree, path):
        panel.cost += 4
        return loop._fit_support(tree, [], {}, "v2")

    def evaluate(stem, *args, **kwargs):
        panel.cost += 4
        stage = int(stem[-1]) + int(stem.startswith("candidate"))
        panel.policy_digest = "abc"[stage] * 64
        # T0 rescues E, then the edits rescue E_R and reduce benign burden.
        trials = []
        for e in panel.b0:
            safe = stage > 0 or e.regime != "E_R"
            burden = .025 if stage == 1 and e.regime in ("N", "R") else 0.
            trials.append(replace(e, safe=safe, burden=burden, target_residual=float(not safe) + burden))
        return trials, [], []

    panel.evaluate, panel.probe = evaluate, probe
    split = dict(tree, root=dict(test=dict(feature="heavy", ge=1), yes=tree["root"], no=tree["root"]))
    proposals = iter((split, tree, None))
    monkeypatch.setattr(loop, "DiscoverPanel", lambda _: panel)
    monkeypatch.setattr(loop, "_propose", lambda *args: next(proposals))
    return out, manifest, loop.run_loop(args)


@pytest.mark.parametrize("index", [0, 1])
def test_new_p1_04_missing_parent_coupling_and_admitted_status(tmp_path, monkeypatch, index):
    out, manifest, ledger = _discover(tmp_path, monkeypatch, 2)
    assert screen._admission(out, manifest)[1].status == "ADMITTED_FOR_DEV"
    assert ledger["admitted_round"] == 2
    path = out / f"round_{index}.json"
    row = json.loads(path.read_bytes())
    del row["parent_coupling"], row["admitted_status"], ledger["admitted_status"]
    path.write_text(json.dumps(row))
    ledger["rounds"][index]["sha256"] = loop._digest(path)
    (out / "ledger.json").write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="uncoupled Discover candidate and parent"):
        screen._admission(out, manifest)


def test_new_p1_05_replay_admissions_from_hashed_rounds(tmp_path, monkeypatch):
    out, _, ledger = _discover(tmp_path, monkeypatch, 3)
    other = shutil.copytree(out, tmp_path / "second")
    assert ledger["admitted_curve"] == [[0, 0.], [8, .5], [16, .95], [28, 1.], [32, 1.]]
    path = other / "ledger.json"
    ledger["arm_name"] = other.name
    path.write_text(json.dumps(ledger))
    assert screen.compare_aulc_dirs([out, other])["arms"][other.name]["AULC_admitted"] == ledger["AULC_admitted"]

    inflated = json.loads(path.read_bytes())
    inflated["admitted_curve"][0][1] = 1.
    del inflated["AULC_admitted"]
    path.write_text(json.dumps(inflated))
    with pytest.raises(ValueError, match="admitted_curve"):
        screen.compare_aulc_dirs([out, other])

    for key in ("AULC_admitted", "time_to_first_admission"):
        incomplete = ledger.copy()
        del incomplete[key]
        path.write_text(json.dumps(incomplete))
        with pytest.raises(ValueError, match="admitted area|first admission"):
            screen.compare_aulc_dirs([out, other])

    for index, field in ((1, 0), (1, 1), (2, 0), (2, 1), (4, 1)):
        points = [p.copy() for p in ledger["admitted_curve"]]
        points[index][field] += 1 if field == 0 else .01
        path.write_text(json.dumps(dict(ledger, admitted_curve=points,
                                        AULC_admitted=compute_admitted_aulc(points))))
        with pytest.raises(ValueError, match="admitted_curve"):
            screen.compare_aulc_dirs([out, other])
    path.write_text(json.dumps(dict(ledger, time_to_first_admission=16)))
    with pytest.raises(ValueError, match="first admission"):
        screen.compare_aulc_dirs([out, other])
    path.write_text(json.dumps(ledger))
    (other / "round_1.json").write_text("{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        screen.compare_aulc_dirs([out, other])
