from dataclasses import replace

import pytest

from cepr_drift.engine import HegelCEPREngine, SelectiveFlatArchiveAgent, _public_argument_diagnostic
from cepr_drift.proposers import ProposalResponse
from cepr_drift.sandbox import SandboxBundle
from cepr_drift.types import EpisodePublicView, ObservableContext, TokenUsage, VerifierVerdict


def public_view():
    case = {"parcel": {"distance": 3}, "delivery_time": 5, "calibration": 2}

    def verify(components):
        result = SandboxBundle(components).call("carrier", "deliver", case["parcel"])
        passed = result == case["delivery_time"]
        return VerifierVerdict(True, (), float(passed), passed, () if passed else ("carrier:early",), "delivery time")

    return EpisodePublicView(
        "synthetic", "delivery", 0, "Match delivery time.", (ObservableContext("parcel"),),
        (case,), (), (), (("carrier", "def deliver(parcel: dict) -> int"),),
        (("carrier", "def deliver(parcel): return 0"),), frozenset(), verify,
    )


@pytest.mark.parametrize("agent_type", [HegelCEPREngine, SelectiveFlatArchiveAgent])
def test_shared_retry_describes_labels_looked_up_on_the_argument(agent_type):
    requests = []

    class Repair:
        def propose(self, request):
            requests.append(request)
            if request.attempt_idx == 0:
                code = "def deliver(box):\n    row = box\n    return row.get('delivery_time', row['distance'])"
            else:
                code = "def deliver(box): return box['distance'] + 2"
            return ProposalResponse({"carrier": code}, TokenUsage(output=1), "{}", "controlled_proposer")

    result = agent_type().run_episode(public_view(), Repair())
    assert result.public_verdict.passed and result.cost_entry.proposer_attempts == 2
    first, retry = requests
    assert "public_argument_shapes" not in first.budgeted_context
    assert retry.diagnostics["public_argument_shapes"] == {"carrier": {
        "function": "deliver", "argument": "parcel", "keys_in_public_argument": ["distance"],
        "wrapper_only_keys": ["calibration", "delivery_time"], "wrapper_only_keys_read_from_argument": ["delivery_time"],
    }}
    assert '"wrapper_only_keys_read_from_argument":["delivery_time"]' in retry.budgeted_context


def test_argument_diagnostic_uses_only_observed_parameters_and_wrapper_only_keys():
    view = public_view()
    direct = {"carrier": "def deliver(box): return box['calibration']"}
    shape = _public_argument_diagnostic(view, direct)["public_argument_shapes"]["carrier"]
    assert shape["wrapper_only_keys_read_from_argument"] == ["calibration"]
    assert not _public_argument_diagnostic(replace(view, component_interfaces=(("carrier", "deliver(item)"),)), direct)
    assert not _public_argument_diagnostic(replace(view, public_train_cases=()), direct)
    includes_key = {"parcel": {"calibration": 2}, "calibration": 3}
    assert not _public_argument_diagnostic(replace(view, public_train_cases=(*view.public_train_cases, includes_key)), direct)
    rebound = {"carrier": "def deliver(box):\n    row = box\n    row = {'calibration': 0}\n    return row['calibration']"}
    assert not _public_argument_diagnostic(view, rebound)
    nested = {"carrier": "def deliver(box): return [box['calibration'] for box in box['distance']]"}
    assert not _public_argument_diagnostic(view, nested)


@pytest.mark.parametrize("rebinding", ["(row := {})", "import math as row"])
def test_rebound_alias_is_not_a_runtime_parameter(rebinding):
    program = f"def deliver(box):\n    row = box\n    {rebinding}\n    return row['calibration']"
    assert not _public_argument_diagnostic(public_view(), {"carrier": program})
