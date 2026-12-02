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

# All three science hashes come from u4pilot_00_baseline_682e547e8.json. The
# fit and prediction hashes come from recording the same calls on 682e547e8.
_U4_GOLDEN = {
    "11_U4_FullHegel": (
        "2e0505be451d897f9b5a6887d0521acdf84ea8e4d4d434596cad980c3c38f9c4",
        "1a8737e893627a274dc04ddda65290bd96b72ededeb36e5c8f22071968503eb1",
        "a34db429c41d0364ead2bf781824487e62e8d697c74824147ac770006d28b033",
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
    if artifact.is_file():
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
