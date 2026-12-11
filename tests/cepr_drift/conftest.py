from contextlib import nullcontext
import json

import pytest


@pytest.fixture
def simulated_provider_wire(monkeypatch):
    """Model the relay's admitted request for tests with a synthetic CLI process."""
    def provider(cmd, timeout, gate):
        model = cmd[cmd.index("-m") + 1]
        effort = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("model_reasoning_effort="))
        body = {"model": model, "reasoning": {"effort": json.loads(effort)}}
        gate.prepare(body, {"Authorization": "Bearer sk-fixture"})
        gate.attestation.update(requested_model_on_wire=model, requested_effort_on_wire=body["reasoning"]["effort"],
                                wire_observation_complete=True)
        return nullcontext(cmd)

    monkeypatch.setattr("cepr_drift.proposers.bounded_provider", provider)
