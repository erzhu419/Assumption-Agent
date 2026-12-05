import hashlib
import json
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_u3_bare_gpt_baseline as bare
import run_u4_empowered_dialectical_benchmark as bench
import u4_external_baselines as external
import u4_transport as transport


def test_u4_codex_argv_is_opt_in_for_both_clients(tmp_path, monkeypatch):
    monkeypatch.delenv("CODEX_ROUTER_ACCOUNT", raising=False)
    common = dict(model="same-model", reasoning_effort="high", mode="mock", use_bwrap_isolation=False)
    base = external.bridge.IsolatedGPTTheoryProposer(mock_response_fn=lambda *_: None, **common)
    options = dict(run_id="argv", journal=external.U4CallJournal(tmp_path, "argv"), forbidden_strings=(), **common)
    legacy = bare.IsolatedBareGPTClient(arm="Bare_GPT_Direct", **options)
    u4 = external.IsolatedU4ExternalGPTClient(arm=external.U4_EXTERNAL_ARMS[0], **options)
    hegel = bench.U4JournaledProposer(stream_key="argv", transport="mock", model="same-model",
                                     allow_concept_invention=True, use_bwrap_isolation=False)

    def capture(client):
        popen = MagicMock()
        proc = popen.return_value.__enter__.return_value
        proc.communicate.return_value = (b"", b"")
        proc.returncode = 0
        monkeypatch.setattr(external.bridge.subprocess, "Popen", popen)
        client._invoke_codex_sandbox(sandbox_dir=tmp_path, stdin_payload="{}")
        return popen.call_args.args[0]

    extras = ("--ignore-user-config", "-c", 'cli_auth_credentials_store="file"',
              "-c", "suppress_unstable_features_warning=true", "--disable", "multi_agent_v2")
    assert transport.U4_CODEX_EXTRA_ARGS == extras
    legacy_argv = capture(base)
    assert base.extra_codex_args == legacy.extra_codex_args == ()
    assert legacy.timeout_seconds == 1200.0 and "--ignore-user-config" not in legacy_argv
    assert capture(legacy) == legacy_argv
    assert legacy_argv[-3:] == ["--model", "same-model", "-"]
    for client in (u4, hegel):
        assert client.timeout_seconds == 2400.0
        assert capture(client) == [*legacy_argv[:-3], *extras, *legacy_argv[-3:]]


def test_four_external_arms_share_zero_tool_and_host_fit_contract():
    (prompt,) = set(external.build_u4_external_instructions(arm) for arm in external.U4_EXTERNAL_ARMS)
    words = " ".join(prompt.lower().split())
    for phrase in ("zero-tool", "read-only", "public observations", "answer directly", "do not call tools",
                   "shell commands", "python", "read files", "browse", "spawn subagents", "expression structure",
                   "free numeric parameters", "bounded nonlinear least squares", "jointly fits shared parameters",
                   "member domains", "domain-local parameters", "bounds", "gauge", "by hand",
                   "exact public feature names", "+ - * / **", "sin cos tanh exp log1p sqrt abs maximum minimum",
                   "family_id", "input_vars", "membership", "scope guards", "one json object",
                   "scientific_rationale", "shared_model_updates", "domain_updates"):
        assert phrase in words
    schema_bytes = transport.serialize_u4_external_payload(external.build_u4_external_json_schema()).encode()
    # SHA-256 of the original 682e547e8 schema in canonical compact JSON.
    assert hashlib.sha256(schema_bytes).hexdigest() == "e38f4a3cba8fc526fbe78d58838086fd944c42de5e2173a6f48d0623b2b34cdd"


def test_external_compact_request_disk_stdin_replay_and_original_precision(tmp_path, monkeypatch):
    arm = external.U4_EXTERNAL_ARMS[0]
    values = (0.12345678901234567, -0.0, 1.0000000000000002)
    rows = tuple((v, 0.1) for v in values)
    batches = [external.WorldObservation(f"batch_{i}", i, d, ("a", "b"), rows, values, 0.01)
               for i, d in enumerate(("domain_β", "domain_a", "domain_β"))]
    full = external._build_u4_public_context(
        arm=arm, lineage_id="roundtrip", step_index=2, focus_domain=None,
        prefix_by_dom={"domain_β": [batches[0], batches[2]], "domain_a": [batches[1]]},
        state=external.U4MemoryArchiveState(), remaining_calls=8, full_prefix_resynthesis=True,
    )
    full["observed_domains"][0]["summary"] = {"fitted": False}
    encode = transport.serialize_u4_external_payload
    compact = transport.project_u4_external_context_for_transport(full)
    assert compact["context_format_version"] == "u4_compact_refs_v1"
    assert [o["evidence_id"] for o in compact["public_observations"]] == ["batch_0", "batch_1", "batch_2"]
    assert [v.hex() for v in compact["public_observations"][0]["y_values"]] == [v.hex() for v in values]
    for original, group in zip(full["observed_domains"], compact["observed_domains"]):
        assert "batches" not in group
        assert group["batch_evidence_ids"] == [o["evidence_id"] for o in original["batches"]]
    assert encode(transport.expand_u4_external_context_refs(json.loads(encode(compact)))) == encode(full)
    assert len(encode(compact).encode()) < len(encode(full).encode())
    assert encode(compact) == json.dumps(compact, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert external._synthesize_public_u4_proposal(compact) == external._synthesize_public_u4_proposal(full)

    ctx_bytes = encode(compact).encode()
    schema = external.build_u4_external_json_schema()
    schema_bytes = encode(schema).encode()
    instructions = external.build_u4_external_instructions(arm).encode()
    request_sha = hashlib.sha256(b"\0".join((instructions, schema_bytes, ctx_bytes))).hexdigest()
    journal = external.U4CallJournal(tmp_path, "stream")
    options = dict(arm=arm, model="fake", reasoning_effort="high", mode="live",
                   run_id="roundtrip", forbidden_strings=(), journal=journal)
    parsed = dict(scientific_rationale="ok", shared_model_updates=[], domain_updates=[])
    attempts = []

    def simulated_call(*, sandbox_dir, stdin_payload):
        attempts.append(1)
        assert stdin_payload.encode() == (sandbox_dir / "public_context.json").read_bytes() == ctx_bytes
        assert (sandbox_dir / "patch_schema.json").read_bytes() == schema_bytes
        assert (sandbox_dir / "instructions.txt").read_bytes() == instructions
        usage = dict(input_tokens=8, cached_input_tokens=0, output_tokens=2)
        return external.bridge._CliAttemptOutput(returncode=0, bwrap_kernel_isolated=True, response=json.dumps(parsed),
                                                 stdout=json.dumps({"type": "turn.completed", "usage": usage}))

    client = external.IsolatedU4ExternalGPTClient(**options)
    kwargs = dict(call_tag="roundtrip", step_index=2, domain_tag="all")
    monkeypatch.setattr(client, "_invoke_codex_sandbox", simulated_call)
    assert client.invoke_u4_call(**kwargs, public_context=full) == parsed
    resumed = external.IsolatedU4ExternalGPTClient(**options)
    monkeypatch.setattr(resumed, "_invoke_codex_sandbox", simulated_call)
    receipt, = resumed.call_receipts
    assert receipt.request_sha256 == request_sha
    assert receipt.base_theory_sha256 == hashlib.sha256(ctx_bytes).hexdigest()
    assert resumed.invoke_u4_call(**kwargs, public_context=full, replay_receipt=receipt) == parsed
    changed = deepcopy(full)
    changed["remaining_calls"] -= 1
    with pytest.raises(external.InfraExecutionPausedError, match="replayed"):
        resumed.invoke_u4_call(**kwargs, public_context=changed, replay_receipt=receipt)
    assert attempts == [1] and len(journal.load_calls()) == 1


def test_u3_default_request_remains_byte_identical(tmp_path):
    arm = "Bare_GPT_Direct"
    context = {"public_observations": [], "notes": "δ"}
    pretty = lambda value: json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False).encode()
    parts = (bare.build_bare_gpt_instructions(arm).encode(), pretty(bare.build_bare_gpt_output_json_schema()),
             pretty(context))

    def assert_original_files(sandbox, payload):
        assert payload == context
        for filename, part in zip(("instructions.txt", "patch_schema.json", "public_context.json"), parts):
            assert (sandbox / filename).read_bytes() == part + b"\n"
        return {"response": dict(scientific_rationale="ok", domain_expressions=[], transfer_expressions=[]),
                "usage": dict(prompt_tokens=1, cached_tokens=0, completion_tokens=1)}

    client = bare.IsolatedBareGPTClient(
        arm=arm, model="fake", mode="mock", reasoning_effort="high", run_id="legacy",
        journal=bare.BareCallJournal(tmp_path, "legacy"), forbidden_strings=(), mock_response_fn=assert_original_files,
    )
    client.invoke_bare_call(call_tag="legacy", step_index=0, domain_tag="all", public_context=context)
    receipt, = client.call_receipts
    assert receipt.request_sha256 == hashlib.sha256(b"\0".join(parts)).hexdigest()

def test_timeout_and_stagger_cli_forwarding(tmp_path, monkeypatch):
    base = ["--output-dir", str(tmp_path)]
    defaults = bench.parse_args(base)
    assert defaults.timeout_seconds == bench.DEFAULT_TIMEOUT_SECONDS == transport.U4_DEFAULT_TIMEOUT_SECONDS == 2400.
    assert defaults.worker_stagger_sec is None
    captured = {}
    def read_options(**options):
        captured.update(options)
        raise StopIteration
    monkeypatch.setattr(bench, "run_u4_benchmark", read_options)
    with pytest.raises(StopIteration):
        bench.main(base + ["--workers", "5", "--timeout-seconds", "3072.25", "--worker-stagger-sec", ".125"])
    assert (captured["workers"], captured["timeout_seconds"], captured["worker_stagger_sec"]) == (5, 3072.25, .125)


@pytest.mark.parametrize("invalid", [0., -1., float("nan"), float("inf"), float("-inf")])
def test_invalid_timeout_rejected_before_dispatch(tmp_path, invalid, monkeypatch):
    monkeypatch.setattr(bench, "_dispatch_u4_jobs_bounded", lambda *a, **kw: pytest.fail("worker admitted"))
    with pytest.raises(SystemExit):
        bench.parse_args(["--output-dir", str(tmp_path), f"--timeout-seconds={invalid}"])
    with pytest.raises(ValueError, match="timeout_seconds"):
        bench.run_u4_benchmark(out_dir=tmp_path, timeout_seconds=invalid)
    assert not (tmp_path / "checkpoints").exists()


def test_direct_stream_timeout_uses_protocol(monkeypatch):
    spec = bench.build_u4_pilot_suite("small")[0]
    for stream, cls, arm, module in (
        (bench.run_u4_hegel_stream, "U4JournaledProposer", "11_U4_FullHegel", bench),
        (external.run_u4_external_stream, "IsolatedU4ExternalGPTClient", external.U4_EXTERNAL_ARMS[0], external),
    ):
        def check(**options):
            assert options["timeout_seconds"] == 3001.25
            raise StopIteration
        monkeypatch.setattr(module, cls, check)
        with pytest.raises(StopIteration):
            stream(spec, arm, protocol={"timeout_seconds": 3001.25}, timeout_seconds=1234.)


def test_resume_protocol_stage_timeout_and_transport_source_digest(tmp_path, monkeypatch):
    spec = bench.build_u4_pilot_suite("small")[0]
    spec = replace(spec, episodes=spec.episodes[:1], nested_calibration_tasks=())
    monkeypatch.setattr(bench, "build_u4_suite_specs", lambda *a, **kw: [spec])
    monkeypatch.setitem(bench.U4_STAGE_ARMS, "stage1_external", ("11_U4_FullHegel",))
    monkeypatch.setitem(bench.U4_STAGE_ARMS, "stage2_ablations", ("00_U4_LocalFixed",))
    # Admit this one-episode fixture through the scientific screening gate to exercise the handoff.
    monkeypatch.setattr(bench, "evaluate_u4_gates", lambda *a, **kw: {
        "stage1_investment_screening_gate": {"passed": True}, "contract_integrity_gate": {"passed": True}})
    stage1 = tmp_path / "stage1"
    first = bench.run_u4_benchmark(out_dir=stage1, workers=1)
    assert first["status"] == "completed" and first["protocol"]["timeout_seconds"] == 2400.
    assert not {"workers", "worker_stagger_sec", "dispatch_runtime"}.intersection(first["protocol"])
    with pytest.raises(bench.U4ProtocolError, match="timeout_seconds"):
        bench.run_u4_benchmark(out_dir=stage1, timeout_seconds=1200., resume=True)
    with monkeypatch.context() as changed:
        original_sha = bench.sha256_bytes
        changed.setattr(bench, "sha256_bytes", lambda path: "0" * 64 if path.name == "u4_transport.py" else original_sha(path))
        with pytest.raises(bench.U4ProtocolError, match="source_code_digest"):
            bench.run_u4_benchmark(out_dir=stage1, resume=True)
    resumed = bench.run_u4_benchmark(out_dir=stage1, workers=3, worker_stagger_sec=.02, resume=True, seal=True)
    assert first["protocol"] == resumed["protocol"] and resumed["cost"] == first["cost"]
    assert resumed["dispatch_runtime"] == dict(requested_workers=3, effective_cap=1, worker_stagger_sec=.02, live_smt_enabled=False)
    assert json.loads((stage1 / "u4_summary.json").read_bytes())["dispatch_runtime"] == resumed["dispatch_runtime"]
    stage2 = dict(out_dir=tmp_path / "stage2", stage1_dir=stage1, stage="stage2_ablations", workers=1)
    with pytest.raises(bench.U4ProtocolError, match="Stage 1 gate or protocol mismatch"):
        bench.run_u4_benchmark(**stage2, timeout_seconds=1200.)
    assert bench.run_u4_benchmark(**stage2)["status"] == "completed"


@pytest.fixture
def u4_dispatch_clock(monkeypatch):
    """Exercise the production dispatcher with deterministic process/clock stand-ins."""
    from collections import deque
    from types import SimpleNamespace
    import u4_transport as transport

    clock = SimpleNamespace(now=0., submissions=[], initializers=[], waits=[])
    monkeypatch.setattr(transport.os, 'sched_getaffinity', lambda _: set(range(32)))
    monkeypatch.setattr(transport.experiment_runtime, 'physical_worker_cpus', lambda: list(range(0, 32, 2)))
    monkeypatch.setattr(transport.experiment_runtime, '_initialize_worker', clock.initializers.append)
    monkeypatch.setattr(transport, 'shutdown_prediction_workers', lambda: None)
    def advance(seconds):
        clock.now += seconds
    monkeypatch.setattr(transport, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=advance))

    class AssignmentQueue(deque):
        put = deque.append
        get = deque.popleft  # Under-provisioned initializers fail immediately.
        def close(self):
            assert not self
        def join_thread(self):
            pass

    class Future:
        def __init__(self, row):
            self.row = row
            self.finishes = clock.now + row['duration']
        def done(self):
            return self.finishes <= clock.now
        def result(self):
            assert self.done()
            return self.row

    class Pool:
        def __init__(self, max_workers, mp_context, initializer, initargs):
            for _ in range(max_workers):
                initializer(*initargs)
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass
        def submit(self, fn, job):
            clock.submissions.append((clock.now, job))
            return Future(fn(job))

    def wait(pending, *, timeout, return_when):
        assert return_when == transport.FIRST_COMPLETED and pending
        clock.waits.append(timeout)
        until_next = max(0., min(f.finishes for f in pending) - clock.now)
        advance(until_next if timeout is None else min(until_next, timeout))
        return {f for f in pending if f.done()}, {f for f in pending if not f.done()}

    monkeypatch.setattr(transport, 'get_context', lambda _: SimpleNamespace(Queue=AssignmentQueue))
    monkeypatch.setattr(transport, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(transport, 'wait', wait)
    return clock


def test_u4_staggered_smt_pool_balances_24_and_refills_immediately(u4_dispatch_clock):
    import u4_transport as transport
    clock = u4_dispatch_clock
    def work(job):
        i, account = job
        duration = {0: 34.625, 23: .25}.get(i, 40.)
        return {'status': 'completed', 'index': i, 'account': account, 'duration': duration}
    rows, peak, meta = transport.dispatch_u4_jobs_bounded(
        [(i,) for i in range(27)], worker_fn=work, workers=24, accounts=('a', 'b', 'c'),
        max_workers_per_account=8, transport_mode='live')
    assert peak == {'a': 8, 'b': 8, 'c': 8}
    assert meta == {'requested_workers': 24, 'effective_cap': 24, 'worker_stagger_sec': 1.5, 'live_smt_enabled': True}
    assert [r['index'] for r in rows] == list(range(27))
    assert [r['account'] for r in rows[:24]] == ['a', 'b', 'c'] * 8
    assert clock.initializers == [(i,) for i in (*range(0, 32, 2), *range(1, 16, 2))]
    times = [stamp for stamp, job in clock.submissions]
    assert times[:24] == [1.5 * i for i in range(24)]
    assert times[24:26] == [34.625, 34.75]
    assert transport.build_worker_cpu_groups(35, live_io_bound=True)[-3:] == [(0,), (1,), (2,)]


@pytest.mark.parametrize('mode', ['mock', 'zero_token'])
def test_u4_cpu_dispatch_retains_physical_ceiling(u4_dispatch_clock, mode):
    import u4_transport as transport
    jobs = [(i,) for i in range(24)]
    rows, _, meta = transport.dispatch_u4_jobs_bounded(
        jobs, worker_fn=lambda _: {'status': 'completed', 'duration': 1.}, workers=24,
        accounts=('a', 'b', 'c'), max_workers_per_account=8, transport_mode=mode)
    assert len(rows) == len(jobs) and meta['effective_cap'] == 16
    assert meta['worker_stagger_sec'] == 0. and meta['live_smt_enabled'] is False
    assert u4_dispatch_clock.initializers == [(i,) for i in range(0, 32, 2)]
    assert transport.resolve_u4_worker_stagger_seconds('live', 1) == 0.
    for invalid in (-1., float('inf'), float('-inf'), float('nan')):
        with pytest.raises(ValueError):
            transport.resolve_u4_worker_stagger_seconds(mode, 16, invalid)


def test_u4_stagger_detects_pause_before_admission_and_drains(u4_dispatch_clock):
    import u4_transport as transport
    def work(job):
        i, account = job
        return {'index': i, 'account': account, 'status': 'paused_unknown_usage' if i == 1 else 'completed',
                'duration': .25 if i == 1 else 40.}
    rows, peak, _ = transport.dispatch_u4_jobs_bounded(
        [(i,) for i in range(10)], worker_fn=work, workers=4, accounts=('a', 'b'),
        max_workers_per_account=2, transport_mode='live', worker_stagger_sec=1.)
    assert [(r['index'], r['status']) for r in rows] == [(0, 'completed'), (1, 'paused_unknown_usage')]
    assert u4_dispatch_clock.submissions == [(0., (0, 'a')), (1., (1, 'b'))]
    assert u4_dispatch_clock.waits == [1., 1., None]
    assert u4_dispatch_clock.now == 40. and peak == {'a': 1, 'b': 1}

# Strong and Offline remain bit-identical to u4pilot_00_baseline_682e547e8.json.
# 11_U4_FullHegel hashes lock deterministic post-active-query-fix U4 science (0.964544 online).
_U4_GOLDEN = {
    "11_U4_FullHegel": (
        "8b226725b0c0fc5deca2fdecd0aa5ea4c4a5e06cf53d7d5df9bbc3bb6c5ee11f",
        "cf8cc8702e45d0592393b912aff39b27c16c700e1fd63f2851dbd123f1a441a7",
        "8f7a1dd41d21b471c5c37eae6dc38c83b16e4f4d2d29d86d70f294eb17c8e0bc",
    ),
    "Strong_Online_MemoryArchive": (
        "f79c8e7be339c3d82956c6f74038165c1053d8af05bf4ee1e1c905f0c8be9baa",
        "b7372110b3d993d2fa9fe73f24fb281301c897f755bdfaa240a96ca265ba43a3",
        "2693b4c55ebe97bd7dd7421b2cdd7da285013418389c5d0fdbf1bc3c484ef882",
    ),
    "Offline_FullHistoryBatch": (
        "f44e94586f5a580feeb840138449135a6832b007b577bc419a80bfeda9591e96",
        "608fe1d5e5e1cc8697ed5c489fc7e8f2801b692a2f7f0775c776d548db0377aa",
        "60b6cbd6e82b2c16f8c439f4594254f6ddd2ddced13e033d53f31e58e7785b91",
    ),
}


def _scientific_fields(result):
    fields = (
        "status", "online_utility_mean", "terminal_utility", "historical_retention_mean",
        "forgetting_max_drop", "successful_zero_call_closure_rate", "final_state_digest",
        "blanket_audit_failures", "nested_calibration_curve", "selective_propagation_metrics",
    )
    summary = {k: result.get(k) for k in fields}
    work = result["non_llm_work"]
    summary.update(
        online_utility_mean_exact=str(result["online_utility_mean_exact"]),
        episode_utilities=[ep.get("episode_utility") for ep in result["episode_timeline"]],
        **{k: work.get(k) for k in ("fits", "verifications", "v_blanket_over_v_full")},
    )
    return summary


def _omit_timing(sample):
    sample.pop("wall_s", None)
    work = sample["nested_calibration_curve"].get("non_llm_work", {})
    for key in ("cpu_ms", "fit_cpu_ms"):
        work.pop(key, None)
    return sample


@pytest.mark.parametrize("arm", _U4_GOLDEN)
def test_u4pilot_00_bit_identical_to_682e547e8(arm, monkeypatch):
    import hashlib
    import json
    from pathlib import Path

    import numpy as np

    import run_u4_empowered_dialectical_benchmark as runner
    import u4_external_baselines as external
    from hegel_machine.cognition import m11_dialectical_engine as engine, m11_theory_state as state

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    fits, predictions = [], []

    def record_fit(fn):
        def recorded(*args, **kwargs):
            result = fn(*args, **kwargs)
            fields = ("ok", "params", "shared_params", "local_params_by_domain")
            fits.append([fn.__name__, {key: result[key] for key in fields if key in result}])
            return result
        return recorded

    for name in ("fit_symbolic_regularized", "fit_joint_shared_mechanism"):
        original = getattr(state, name)
        wrapped = record_fit(original)
        for module in (state, engine, external, runner):
            if getattr(module, name, None) is original:
                monkeypatch.setattr(module, name, wrapped)

    original_digest = external.prediction_digest

    def record_prediction(status, values):
        raw_sha = None
        if values is not None:
            raw_sha = hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()
        predictions.append([status, raw_sha])
        return original_digest(status, values)

    monkeypatch.setattr(external, "prediction_digest", record_prediction)
    spec = runner.build_u4_pilot_suite("medium")[0]
    run = runner.run_u4_hegel_stream if arm in runner.U4_HEGEL_ARMS else external.run_u4_external_stream
    actual = _omit_timing(_scientific_fields(run(spec, arm, protocol={"transport_mode": "zero_token"})))
    artifact = Path("/mnt/c/Users/erzhu/.gemini/antigravity/brain/fe485421-db8d-4ae8-8634-22d2ea09b921/"
                    "scratch/u4pilot_00_baseline_682e547e8.json")
    if artifact.is_file() and arm != "11_U4_FullHegel":
        assert actual == _omit_timing(json.loads(artifact.read_text(encoding="utf-8"))[arm])
    assert (digest(actual), digest(predictions), digest(fits)) == _U4_GOLDEN[arm]


def test_symbolic_fast_path_rejects_feature_named_as_fit_prior():
    from hegel_machine.cognition.m11_theory_state import fit_symbolic_regularized

    # On a single row the feature array could broadcast as a scalar prior.
    # The trial parameter dictionary has never exposed feature names as parameters.
    result = fit_symbolic_regularized(
        "a*x", ("x",), [[2.]], [4.], ("a",), prior_mean={"x": 2.},
        prior_precision_sqrt={"x": 1.}, prior_param_names=("x",), compute_support_summary=False,
    )
    assert result["ok"] is False


def test_u4_sparse_domain_runs_exploratory_active_query_before_llm():
    import numpy as np
    from hegel_machine.cognition.m11_contracts import TheoryNode, WorldObservation
    from hegel_machine.cognition.m11_dialectical_engine import CandidateProposal, DialecticalRevisionEngine
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
    from hegel_machine.cognition.m12_revision_policy import PolicyGuidedRevisionEngine

    class Oracle:
        def __init__(self):
            self.calls = 0
        def allowed_bounds(self, _dom):
            return ((0.05, 5.0), (-1.0, 1.0))
        def __call__(self, _dom, _fnames, rows, _is_int=False, _ivar=None):
            self.calls += 1
            return [float(2.0 * np.sin(1.8 * r[0]) * np.exp(-0.2 * r[0]) + 0.5 * r[1]) for r in rows]

    oracle = Oracle()
    llm_rows = []
    def fake_llm(pub_state, obs, _diag, _blanket=None):
        llm_rows.append(sum(len(o.observation.x_rows) for o in pub_state.obligations.values() if o.domain == obs.domain))
        return []

    eng = DialecticalRevisionEngine(
        arm="FullHegel", u4_empowered_mode=True, u4_zero_call_closure_enabled=True,
        active_disambiguation_mode="predictive_underdetermination", active_query_oracle=oracle,
        active_query_points_per_call=4, max_active_queries=6, max_active_queries_per_generation=2,
        max_active_queries_per_step=1, external_proposer=fake_llm,
    )
    guided = PolicyGuidedRevisionEngine(eng, learned_policy=bench.build_u4_calibrated_initial_policy(), mode="learned")
    th = GlobalTheoryState()
    x3 = ((0.3, -0.4), (1.1, 0.2), (2.2, 0.7))
    obs3 = WorldObservation("ev_sp3", 0, "d_sp", ("x0", "x1"), x3, tuple(oracle("d_sp", ("x0", "x1"), x3)), 0.05)
    oracle.calls = 0

    # Zero-DoF sparse n=3, k_free=3 donor interpolation must NOT pass zero-call closure gate.
    cand_3 = th.clone()
    cand_3.upsert_node(TheoryNode(node_id="nd3", domain="d_sp", layer_role="mid_mechanism", claim="x0", basis_terms=["x0"], weights=[1.0]))
    gate3 = eng.evaluate_zero_call_closure_gate(
        [CandidateProposal(action="ConceptInstantiate", candidate_theory=cand_3, primary_node_id="nd3", gate_passed=True, gate_reason="ok", new_rmse=0.001, history_loss=0.0, donor_support_rows=18, k_free_target=3)],
        th, obs3,
    )
    assert gate3["passed"] is False and gate3["unambiguous_fast_path"] is False

    guided.hegel_step(th, obs3)
    assert oracle.calls == 1 and llm_rows == [7] and "ev_sp3_active_query" in th.obligations


def test_u4_strict_box_check_rejects_fractional_power_on_negative_feature():
    from hegel_machine.cognition.m11_contracts import WorldObservation

    state = external.U4MemoryArchiveState()
    state.set_domain_model(
        "d_old", feature_names=("x0", "x1"),
        expression="a * x0 ** p + b * x1 + c",
        local_param_names=("a", "p", "b", "c"),
        local_params={"a": 1.0, "p": 1.7, "b": 0.5, "c": 0.1},
        param_bounds={"p": (0.2, 3.0)},
    )
    cal = WorldObservation(
        "cal_neg", 0, "d_new", ("x0", "x1"),
        ((-0.6, 0.4), (-0.2, 1.2), (0.3, 2.0), (0.7, 3.1)),
        (0.2, 0.6, 1.1, 1.7), 0.05,
    )
    res = state.calibrate_on_observation(cal, max_nfev=60, compute_support=False)
    assert res["ok"] and res["mode"] != "archived_domain_transfer"
    det = state.predict_domain_detailed("d_new", ("x0", "x1"), [[-0.8, 0.5], [0.8, 3.5]])
    assert det["status"] == "valid"


def test_u4_hegel_compact_json_and_selective_concept_revision_prompt():
    from hegel_machine.cognition.m11_contracts import WorldObservation
    from hegel_machine.cognition.m11_dialectical_engine import ConflictDiagnosis
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    th = GlobalTheoryState()
    obs = WorldObservation("ev0", 0, "d_0", ("x0",), ((0.5,), (1.5,)), (1.0, 3.0), 0.05)
    diag = ConflictDiagnosis(conflict_kind="systematic_residual", residual_rmse=1.0, tolerance=0.05, explanation_path=())
    u4_prop = external.bridge.IsolatedGPTTheoryProposer(
        arm="FullHegel", model="fake", reasoning_effort="high", mode="mock",
        allow_concept_invention=True, dialectical_context=True, generation_context=True,
        u4_empowered_context=True, mock_response_fn=lambda *_: None,
    )
    u3_prop = external.bridge.IsolatedGPTTheoryProposer(
        arm="FullHegel", model="fake", reasoning_effort="high", mode="mock",
        allow_concept_invention=True, dialectical_context=True, generation_context=True,
        u4_empowered_context=False, mock_response_fn=lambda *_: None,
    )
    b4 = u4_prop.build_scientific_request_bundle(th, obs, diag)
    b3 = u3_prop.build_scientific_request_bundle(th, obs, diag)
    assert "\n" not in b4["ctx_json"] and "\n" not in b4["schema_json"]
    assert "\n" in b3["ctx_json"] and "\n" in b3["schema_json"]
    assert len(b4["ctx_json"]) < len(json.dumps(b4["public_context"], indent=2, sort_keys=True, ensure_ascii=False))
    assert "selectively propagating `c_id`" in b4["instructions_txt"]
    assert "reference-gauge sign flips" in b4["instructions_txt"]


def test_u4_strict_box_check_expands_signed_axis_for_log1p():
    ok = transport.strict_expression_valid_on_box(
        "b - a * log1p(k * x0) + c * x1",
        ("x0", "x1"),
        ((-0.15, 0.2), (0.15, 0.5)),
        {"b": 1.0, "a": 1.0, "k": 1.2, "c": 0.5},
    )
    assert ok is False
    ok_pos = transport.strict_expression_valid_on_box(
        "b - a * log1p(k * x0) + c * x1",
        ("x0", "x1"),
        ((0.2, -0.15), (0.5, 0.15)),
        {"b": 1.0, "a": 1.0, "k": 1.2, "c": 0.5},
    )
    assert ok_pos is True


def test_u4_wormhole_repair_guards_nonfinite_lipschitz_with_concepts():
    from hegel_machine.cognition.m11_contracts import ConceptContract, GeneralizedWormhole, SymbolicMechanism, TheoryNode, WorldObservation
    from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    th = GlobalTheoryState()
    th.register_concept_node(ConceptContract(
        concept_id="c_lip", version=1, input_roles=("__a0",), output_role="y",
        body_ir="tanh(p0 * __a0)", parameter_names=("p0",), parameter_values={"p0": 1.0},
        epistemic_status="active", scope_tier="global",
    ))
    donor = TheoryNode(
        node_id="src_c", domain="d_src", layer_role="mid_mechanism", claim="c_lip",
        metadata={"symbolic_mechanism": SymbolicMechanism("a * c_lip(x0)", ("a",), (), {}, {"a": 2.0}).to_dict(), "bound_concept_versions": {"c_lip": 1}},
    )
    tgt = TheoryNode(
        node_id="tgt_c", domain="d_tgt", layer_role="mid_mechanism", claim="c_lip_tgt",
        metadata={"symbolic_mechanism": SymbolicMechanism("a * c_lip(x0)", ("a",), (), {}, {"a": 2.0}).to_dict(), "bound_concept_versions": {"c_lip": 1}, "bound_wormhole_id": "wh_c", "wormhole_sync_donor": True},
    )
    th.upsert_node(donor)
    th.upsert_node(tgt)
    th.register_wormhole(GeneralizedWormhole(
        wormhole_id="wh_c", source_node_id="src_c", target_node_id="tgt_c",
        input_mapping={"role_map": {"__r0": "x0"}}, output_mapping={"scale": 1.0, "shift": 0.0},
        epistemic_status="validated",
    ))
    obs = WorldObservation("ev_wh", 1, "d_tgt", ("x0",), ((0.5,), (1.0,), (2.0,), (3.0,)), (1.4, 2.3, 2.9, 3.0), 0.05)
    eng = DialecticalRevisionEngine(arm="FullHegel", u4_empowered_mode=True)
    # Must never crash with ValueError("preservation_contract numeric bounds must be finite and valid").
    props = eng._propose_unify(th, obs, initial_rmse=1.0)
    assert isinstance(props, list)


def test_u4_strict_box_check_expands_ambiguous_few_shot_axis_for_fractional_power():
    # When n<=4 and no axis has shown negative samples yet, axes with hi<=1.25 could be signed [-1,1].
    ok_ambig = transport.strict_expression_valid_on_box(
        "b + a * x0 ** r + c * x1",
        ("x0", "x1"),
        ((0.88, 0.25), (0.52, 0.49)),
        {"b": 1.0, "a": 1.0, "r": 2.21, "c": 0.5},
    )
    assert ok_ambig is False
    # Once x1 is already observed negative, x0 is known non-negative and log1p(k*x0) stays valid.
    ok_known = transport.strict_expression_valid_on_box(
        "b + a * log1p(k * x0) + c * x1",
        ("x0", "x1"),
        ((0.25, -0.15), (0.85, 0.45)),
        {"b": 1.0, "a": 1.0, "k": 1.2, "c": 0.5},
    )
    assert ok_known is True


def test_u4_empowered_active_query_stays_observational_for_patch_fitting():
    from hegel_machine.cognition.m11_contracts import SymbolicMechanism, TheoryNode, WorldObservation
    from hegel_machine.cognition.m11_dialectical_engine import CandidateProposal, DialecticalRevisionEngine
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
    import numpy as np

    obs = WorldObservation("ev_aq", 2, "d0", ("x0", "x1"), ((0.5, 0.2), (1.0, -0.3), (1.5, 0.4)), (1.0, 2.0, 3.0), 0.05)
    t1, t2 = GlobalTheoryState(), GlobalTheoryState()
    t1.upsert_node(TheoryNode("n1", "d0", "mid_mechanism", "m1", metadata={"symbolic_mechanism": SymbolicMechanism("a * x0", ("a",), (), {}, {"a": 2.0}).to_dict()}))
    t2.upsert_node(TheoryNode("n2", "d0", "mid_mechanism", "m2", metadata={"symbolic_mechanism": SymbolicMechanism("a * x0 + b * x1", ("a", "b"), (), {}, {"a": 2.0, "b": 1.5}).to_dict()}))
    c1 = CandidateProposal(action="Specialize", candidate_theory=t1, primary_node_id="n1")
    c2 = CandidateProposal(action="Specialize", candidate_theory=t2, primary_node_id="n2")
    pool = np.asarray([[0.5, -0.8], [3.0, 0.9], [4.0, -0.9]], dtype=float)
    eng_u4 = DialecticalRevisionEngine(arm="FullHegel", u4_empowered_mode=True)
    _, _, _, q_is_int, q_int_var = eng_u4._pair_probe_disagreement(obs, pool, c1, c2)
    assert q_is_int is False and q_int_var is None


def test_u4_blanket_audit_tolerates_prior_unvalidated_unrelated_obligation():
    from hegel_machine.cognition.m11_contracts import ConservativeExtensionCert, SymbolicMechanism, TheoryNode, WorldObservation
    from hegel_machine.cognition.m11_revision_blanket import audit_blanket_with_fault_injection
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    prior = GlobalTheoryState()
    n_a = TheoryNode("n_a", "d_a", "mid_mechanism", "ma", metadata={"symbolic_mechanism": SymbolicMechanism("a * x0", ("a",), (), {}, {"a": 2.0}).to_dict()})
    prior.upsert_node(n_a)
    obs_a = WorldObservation("ev_a", 1, "d_a", ("x0",), ((1.0,), (2.0,)), (2.0, 4.0), 0.05)
    obs_u = WorldObservation("ev_u", 2, "d_u", ("x0",), ((1.0,), (2.0,)), (5.0, 9.0), 0.05)
    prior.append_observation(obs_a)
    prior.explain_obligation(obs_a, update_ledger=True)
    prior.append_observation(obs_u)
    prior.explain_obligation(obs_u, update_ledger=True)
    cert = ConservativeExtensionCert(
        certificate_id="cert:Generalize:n_a", action="Generalize", candidate_node_id="n_a",
        parent_node_ids=[], old_success_preservation=1.0, residual_explanation_gain=1.0,
        limiting_case_reduction_fidelity=1.0, mdl_compression_delta=0.0,
        novel_prediction_readiness=1.0, max_historical_regression=0.0, relation_types=["generalizes"],
        candidate_node_version=1, verifier_version="m11_v3",
        candidate_guard_digest=n_a.guard_digest(),
        candidate_semantic_digest=prior.node_semantic_digest("n_a", ignore_backlinks=True),
        bound_evidence_digests={"ev_a": obs_a.observation_digest(), "ev_u": obs_u.observation_digest()},
        approved=True,
    )
    prior.certificates.append(cert)
    cand = prior.clone()
    n_a2 = cand.nodes["n_a"]
    n_a2.version = 2
    n_a2.claim = "ma_v2"
    cand.upsert_node(n_a2)
    cand.explain_obligation(obs_a, update_ledger=True)
    aud = audit_blanket_with_fault_injection(prior, cand, fault_mode="none")
    assert aud["audit_passed"] is True and not aud["stale_certificate_ids"]


def test_u4_strict_box_check_catches_narrow_interior_rational_log1p_pole():
    # Pole at x0=-1/3 with narrow singular strip (-0.3333, -0.3125) inside [-1.25, 1.25].
    ok = transport.strict_expression_valid_on_box(
        "b + a * log1p(k * x0 / (1 + h * x0)) + c * x1",
        ("x0", "x1"),
        ((-0.5, 0.2), (0.5, 1.0), (0.8, 2.0), (-0.8, 3.0), (0.1, 4.0)),
        {"b": 1.0, "a": 0.1, "k": 0.2, "h": 3.0, "c": 1.0},
    )
    assert ok is False


def test_u4_domain_pullback_guard_catches_negative_shift_log1p_singularity():
    import numpy as np
    from hegel_machine.cognition.m11_contracts import ConceptContract, SymbolicMechanism, TheoryNode, WorldObservation
    from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    # Positive-domain ln(x0) = log1p(x0 - 1) stays valid on strictly positive covariates.
    assert transport.strict_expression_valid_on_box(
        "b + a * log1p(x0 - 1)",
        ("x0",),
        ((0.25,), (1.0,), (6.25,)),
        {"b": 1.0, "a": 2.0},
    ) is True
    # Shifted singularity log1p(4*x0 - 1.9) survives x0>=0.25 locally but fails at 0.25*lo=0.0625.
    assert transport.strict_expression_valid_on_box(
        "b + a * log1p(4 * x0 - 1.9)",
        ("x0",),
        ((0.25,), (1.0,), (6.25,)),
        {"b": 1.0, "a": 2.0},
    ) is False

    # Wormhole pullback into a log1p(__a0 - 1) concept must reject negative affine shifts that
    # cross <= 0 below observed training min (0.25 -> 0.0625), preventing unseen covariate-shift crashes.
    th = GlobalTheoryState()
    c_log = ConceptContract(
        concept_id="c_log_pos", version=1, input_roles=("__a0",), output_role="y",
        body_ir="p0 + p1 * log1p(__a0 - 1)", parameter_names=("p0", "p1"),
        parameter_values={"p0": 1.0, "p1": 2.0}, epistemic_status="active", scope_tier="global",
    )
    th.register_concept_node(c_log)
    c_node = th.nodes["concept:c_log_pos"]
    x_tr = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 6.25], dtype=float)
    # True target has a negative shift (-0.22) that is valid on x>=0.25 yet singular at x=0.125!
    y_tr = 1.0 + 2.0 * np.log(x_tr - 0.22)
    obs = WorldObservation("ev_log", 1, "d_shifted", ("x0",), tuple((float(v),) for v in x_tr), tuple(float(v) for v in y_tr), 0.15)
    eng = DialecticalRevisionEngine(arm="FullHegel", u4_empowered_mode=True)
    fit = eng._fit_l3_wormhole_morphism(th, c_node, ["__a0"], ["__r0"], ("x0",), [obs])
    if fit is not None:
        _, in_map, _, _, _, _ = fit
        sx = float((in_map.get("scales") or {}).get("__r0", 1.0))
        tx = float((in_map.get("shifts") or {}).get("__r0", 0.0))
        # Must remain strictly inside log1p(__a0 - 1) domain at lower covariate shift x0=0.125!
        assert sx * 0.125 + tx > 0.0
    # And explicit verification of a singular negative-shift binding must fail cleanly.
    cand_th = th.clone()
    bad_node, _ = eng._bind_domain_node_to_concept(
        cand_th, contract=c_log, target_id="inst_bad_shift", domain="d_shifted",
        in_map={"role_map": {"__r0": "x0"}, "scales": {"__r0": 1.0}, "shifts": {"__r0": -0.22}},
        out_map={"scale": 1.0, "shift": 0.0}, morphism_kind="affine_scale", hop_rmse=0.0,
        tolerance=0.15, step_index=1, donor_rows=6, source_evidence_ids=["ev_log"],
        x_ref=x_tr.reshape(-1, 1), feature_names=("x0",),
    )
    ok_rt, _ = eng._verify_concept_roundtrip_and_stability(cand_th, bad_node, [obs])
    assert ok_rt is False
