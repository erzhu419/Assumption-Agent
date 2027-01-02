"""Exercise acquisition with synthetic Bench2Drive files, a fake clock and no GPUs."""
from hashlib import sha256
import json
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest

from hegel_contingency.canonical import canonical_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "hegel_contingency"))
from v7 import run_v7_campaign as runner


ARMS = ("VAD_NATIVE", "VAD_TRACKER_ONLY", "VAD_V7_MANEUVER")
NAME = "RouteScenario_24906_rep0_Town03_Accident_1_1_01_02_07_48_43"


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _episode(directory, status="Completed", collisions=(), steps=None):
    record = dict(route_id="RouteScenario_24906_rep0", status=status, save_name=NAME,
                  infractions=dict(collisions_layout=[], collisions_pedestrian=[],
                                   collisions_vehicle=list(collisions)),
                  meta=dict(route_length=119.157),
                  scores=dict(score_route=100 if status == "Completed" else 31.48))
    checkpoint = dict(progress=[1, 1], records=[record])
    _write(directory / "result.json", dict(entry_status="Finished", _checkpoint=checkpoint))
    if steps is None:
        steps = [dict(decision_frame=1306, step=0)]
    return _write(directory / "telemetry" / (NAME + "_telemetry.json"),
                  dict(save_name=NAME, arm_name=ARMS[0], steps=steps))


@pytest.fixture
def attempt(tmp_path):
    return runner.prepare_attempt(tmp_path, "a1", dict(arm=ARMS[0]))


@pytest.mark.parametrize("status,log,expected", [
    ("Completed", "", "completed"),
    ("Failed - TickRuntime", "", "driving_failure"),
    ("Failed - Agent crashed", "", "worker_error"),
    ("Failed - Agent crashed", "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)",
     "infra_oom"),
    ("Failed - Agent crashed", "CUDA out of memory. Tried to allocate 92.00 MiB", "infra_oom"),
    ("Failed - TickRuntime", "CUDA out of memory at frame 1306", "infra_oom"),
    ("Failed - Simulator crashed", "", "infra_carla"),
    ("Failed - Agent crashed", "Segmentation fault (core dumped)", "infra_carla"),
    ("Failed - Agent crashed", "RuntimeError: time-out of 60000ms while waiting for the simulator",
     "infra_timeout"),
    ("Failed - Agent crashed", "Watchdog timeout", "infra_timeout"),
])
def test_evaluator_and_process_evidence(attempt, status, log, expected):
    # The evaluator can exit successfully and mark entry_status Finished even on OOM.
    telemetry = _episode(attempt, status)
    (attempt / "runner.log").write_text(log, encoding="utf-8")
    row = runner.classify_v7_attempt(attempt, exit_code=0)
    assert row["evaluator_status"] == status
    assert row["failure_origin"] == expected
    assert row["first_contact_frame"] is None
    evidence = attempt / "evidence.json"
    assert _read(evidence)["failure_origin"] == expected
    assert row["failure_evidence_digest"] == sha256(evidence.read_bytes()).hexdigest()
    assert row["result_digest"] == sha256((attempt / "result.json").read_bytes()).hexdigest()
    assert row["telemetry_digest"] == sha256(telemetry.read_bytes()).hexdigest()


def test_oom_before_first_tick_with_only_telemetry_error(attempt):
    trace = _episode(attempt, status="Failed - Agent crashed", steps=[])
    _write(trace, dict(_read(trace), error="CUDA error: CUBLAS_STATUS_ALLOC_FAILED"))
    row = runner.classify_v7_attempt(attempt)
    assert row["failure_origin"] == "infra_oom"
    assert not row["selected"]


def test_carla_startup_crash_without_checkpoint(attempt):
    _write(attempt / "result.json", dict(attempt_uid="a1", exit_code=1, terminal_status="CARLA crash"))
    row = runner.classify_v7_attempt(attempt, exit_code=1)
    assert row["failure_origin"] == "infra_carla"
    assert not row["selected"]


@pytest.mark.parametrize("kwargs,expected", [
    (dict(watchdog="startup"), "infra_timeout"),
    (dict(watchdog="episode"), "infra_timeout"),
    (dict(cancelled=True), "cancelled"),
    ({}, "worker_error"),
])
def test_interrupted_before_checkpoint(attempt, kwargs, expected):
    row = runner.classify_v7_attempt(attempt, exit_code=-15, **kwargs)
    assert row["failure_origin"] == expected
    assert row["telemetry_digest"] is None


@pytest.mark.parametrize("collisions,contact,expected", [
    ([dict(frame=1310), dict(frame=1308)], False, 1308),
    (["Agent collided against object at frame 1309"], False, 1309),
    ([dict(frame=1310)], True, 1306),
    (["Agent collided against object with type=vehicle.dodge and id=111 at (x=223.935, y=-180.09)"],
     True, 1306),
])
def test_first_contact_uses_earliest_observed_frame(attempt, collisions, contact, expected):
    steps = [dict(step=0, decision_frame=1305), dict(step=1, decision_frame=1306, collision=contact)]
    _episode(attempt, "Failed - TickRuntime", collisions, steps)
    row = runner.classify_v7_attempt(attempt)
    assert row["first_contact_frame"] == expected
    assert row["failure_origin"] == "driving_failure"


def test_collision_without_a_frame_stays_unresolved(attempt):
    _episode(attempt, collisions=["Agent collided against object with type=vehicle.dodge and id=111"])
    row = runner.classify_v7_attempt(attempt)
    assert row["first_contact_frame"] is None
    assert row["unresolved_contact"] is True


def test_match_telemetry_to_worker_and_route(tmp_path):
    config = dict(arm=ARMS[0], perception_score_threshold=.35)
    directory = runner.prepare_attempt(tmp_path, "native", config)
    trace = _episode(directory)
    binding = canonical_digest(_read(directory / "agent_config.json"))
    _write(trace, dict(_read(trace), config_digest=binding))
    assert runner.classify_v7_attempt(directory, route_id="24906")["selected"]
    assert not runner.classify_v7_attempt(directory, route_id="28147")["selected"]
    _write(trace, dict(_read(trace), arm_name=ARMS[1]))
    assert runner.classify_v7_attempt(directory)["failure_origin"] == "worker_error"


def test_concurrent_telemetry_is_isolated_per_attempt(tmp_path, attempt):
    config = dict(arm=ARMS[0], telemetry_dir="legacy/shared")
    other = runner.prepare_attempt(tmp_path, "a2", config)
    for directory, uid in ((attempt, "a1"), (other, "a2")):
        assert directory == tmp_path / "attempts" / uid
        assert (directory / "telemetry").is_dir()
        assert (directory / "metrics").is_dir()
        assert _read(directory / "agent_config.json")["telemetry_dir"] == str(directory / "telemetry")
    # Reproduce the concurrent startup crash that previously borrowed another GPU's trace.
    _episode(attempt)
    (other / "runner.log").write_text("Simulator crashed", encoding="utf-8")
    failed = runner.classify_v7_attempt(other, exit_code=1)
    assert failed["failure_origin"] == "infra_carla"
    assert failed["telemetry_digest"] is None
    assert runner.classify_v7_attempt(attempt)["failure_origin"] == "completed"
    with pytest.raises(FileExistsError):
        runner.prepare_attempt(tmp_path, "a1", config)


def test_latin_square_balances_each_position():
    orders = [runner.latin_square_order(0, repeat) for repeat in (1, 2, 3)]
    assert orders == [ARMS, ARMS[1:] + ARMS[:1], ARMS[2:] + ARMS[:2]]
    assert runner.latin_square_order(1, 1) == orders[1]


@pytest.mark.parametrize("host,carla,vad,adapter,icd", [
    ("huiwei", 0, 1, 1, "/etc/vulkan/icd.d/nvidia_icd.json"),
    ("huiwei-Super-Server", 1, 0, 0, "/etc/vulkan/icd.d/nvidia_icd.json"),
    ("erzhu419", 0, 1, 0, "/usr/share/vulkan/icd.d/nvidia_icd.json"),
    ("erzhu419-Super-Server", 1, 0, 1, "/usr/share/vulkan/icd.d/nvidia_icd.json"),
])
def test_split_gpu_host_mapping(host, carla, vad, adapter, icd):
    settings = runner.gpu_settings(host, "split", carla, vad)
    assert settings["vulkan_adapter"] == adapter
    assert settings["VK_ICD_FILENAMES"] == icd
    assert settings["CUDA_VISIBLE_DEVICES"] == str(vad)


def test_node007_split_gpu_1_and_2_settings():
    settings = runner.gpu_settings("node007", "split", 1, 2)
    assert settings["vulkan_adapter"] == 1
    assert settings["CUDA_VISIBLE_DEVICES"] == "2"
    assert settings["VK_ICD_FILENAMES"] == "/etc/vulkan/icd.d/nvidia_icd.json"
    assert runner.gpu_settings("node007", "single", 3, 3)["vulkan_adapter"] == 3
    for carla, vad in ((4, 2), (1, 4), (-1, 2), (1, -1)):
        with pytest.raises(ValueError):
            runner.gpu_settings("node007", "split", carla, vad)


@pytest.mark.parametrize("mode,carla,vad", [("split", 0, 0), ("single", 0, 1)])
def test_gpu_mode_matches_physical_assignment(mode, carla, vad):
    with pytest.raises(ValueError):
        runner.gpu_settings("huiwei", mode, carla, vad)


@pytest.fixture(autouse=True)
def clear_slurm_lease(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)


@pytest.fixture
def progress(tmp_path, monkeypatch):
    path = tmp_path / "progress.json"
    monkeypatch.setenv("SCHEDULEURM_PROGRESS_FILE", str(path))
    return path


def _campaign_args(root, *, gpu_mode="split", arm=ARMS[0], carla_idx=0, vad_idx=1):
    cell = dict(route_id="24906", repeat_idx=1, agent_config=dict(device="cuda:0"))
    if arm:
        cell.update(arm_id=arm, attempt_uid="probe")
    schedule = _write(root / "schedule.json", [cell])
    routes = root / "dev.xml"
    routes.write_text('<routes><route id="24906" town="Town03"/></routes>', encoding="utf-8")
    carla = root / "carla"
    carla.mkdir()
    for file in (root / "leaderboard_evaluator.py", root / "agent.py", carla / "CarlaUE4.sh"):
        file.touch()
    return [
        "--schedule-json", str(schedule), "--output-dir", str(root / "output"),
        "--routes", str(routes), "--agent", str(root / "agent.py"),
        "--evaluator", str(root / "leaderboard_evaluator.py"), "--carla-root", str(carla),
        "--shard", "block_0", "--gpu-mode", gpu_mode, "--carla-cuda-idx", str(carla_idx),
        "--vad-cuda-idx", str(vad_idx if gpu_mode == "split" else carla_idx),
    ]


def _arg(command, key):
    return command[command.index(key) + 1]


@pytest.mark.parametrize("host,adapter,icd", [
    ("huiwei", "1", "/etc/vulkan/icd.d/nvidia_icd.json"),
    ("erzhu419", "0", "/usr/share/vulkan/icd.d/nvidia_icd.json"),
])
def test_dry_run_split_gpu_launch_plan(tmp_path, capsys, progress, host, adapter, icd):
    args = _campaign_args(tmp_path, arm=None) + ["--dry-run", "--hostname", host]
    assert runner.main(args) == 0
    plans = json.loads(capsys.readouterr().out)
    assert [plan["arm_id"] for plan in plans] == list(ARMS)
    assert len({plan["attempt_uid"] for plan in plans}) == 3
    for plan in plans:
        directory = tmp_path / "output" / "attempts" / plan["attempt_uid"]
        env, cmd = plan["env"], plan["command"]
        assert cmd[0] == sys.executable
        assert env["CUDA_VISIBLE_DEVICES"] == "1"
        assert env["VK_ICD_FILENAMES"] == icd
        assert env["SAVE_PATH"] == str(directory / "metrics")
        assert env["CARLA_ROOT"] == str(directory / "carla")
        assert _arg(cmd, "--gpu-rank") == adapter
        assert _arg(cmd, "--timeout") == "120.0"
        assert _arg(cmd, "--routes-subset") == "24906"
        assert _arg(cmd, "--checkpoint") == str(directory / "result.json")
        assert _arg(cmd, "--debug-checkpoint") == str(directory / "debug.txt")
        assert _arg(cmd, "--agent-config") == str(directory / "agent_config.json")
        assert "-quality-level=Epic" in plan["carla_flags"]
    assert not (tmp_path / "output").exists()
    assert not progress.exists()


def test_missing_python_bin_is_allowed_only_in_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner.socket, "gethostname", lambda: "node007")
    wrapper = str(tmp_path / "b2d_vad_py38")
    args = _campaign_args(tmp_path, carla_idx=2, vad_idx=1) + [
        "--python-bin", wrapper, "--pool-size-mb", "0"]
    assert runner.main(args + ["--dry-run"]) == 0
    plan, = json.loads(capsys.readouterr().out)
    assert plan["command"][0] == wrapper
    assert _arg(plan["command"], "--port") == "20020"
    assert _arg(plan["command"], "--traffic-manager-port") == "8020"
    with pytest.raises(SystemExit):
        runner.main(args)
    assert "missing --python-bin" in capsys.readouterr().err


@pytest.mark.parametrize("mode,size", [("single", "-1"), ("split", "600")])
def test_invalid_streaming_pool(tmp_path, capsys, mode, size):
    args = _campaign_args(tmp_path, gpu_mode=mode)
    with pytest.raises(SystemExit):
        runner.main(args + ["--dry-run", "--hostname", "huiwei", "--pool-size-mb", size])
    assert "--pool-size-mb" in capsys.readouterr().err


LEDGER_FIELDS = set("""
    dispatch_uid attempt_uid route_id repeat_idx arm_id physical_gpu_uuid carla_gpu_uuid
    vad_gpu_uuid vulkan_adapter gpu_mode vram_peak_mb renderer_digest worker_binding_digest
    runner_status evaluator_status failure_origin failure_evidence_digest first_contact_frame
    result_digest telemetry_digest terminal_or_cancelled elapsed_s exit_code
""".split())


def _ledger(tmp_path):
    path = tmp_path / "output" / "ledgers" / "block_0_attempts.jsonl"
    line, = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(line)
    assert LEDGER_FIELDS <= row.keys()
    assert (row["route_id"], row["repeat_idx"], row["arm_id"]) == ("24906", 1, ARMS[0])
    assert row["attempt_uid"] == "probe"
    assert row["dispatch_uid"] and row["renderer_digest"] and row["worker_binding_digest"]
    return row


@pytest.mark.parametrize("host,carla,vad,adapter,script,direct", [
    ("huiwei-Super-Server", 0, 1, 1, "CarlaUE4.sh", False),
    ("node007", 1, 2, 1, "CarlaUE4_node007.sh", False),
    ("node007", 3, 2, 3, "CarlaUE4_node007.sh", True),
])
def test_split_worker_and_carla_launcher_receive_separate_devices(
        tmp_path, monkeypatch, progress, host, carla, vad, adapter, script, direct):
    """Exercise the real process boundary with a CPU-only evaluator and server stub."""
    args = _campaign_args(tmp_path, carla_idx=carla, vad_idx=vad) + ["--timeout", "135"]
    monkeypatch.setattr(runner.socket, "gethostname", lambda: host)
    monkeypatch.setattr(runner, "_gpu_snapshot", lambda: {carla: ("GPU-C", 42), vad: ("GPU-V", 55)})
    server = tmp_path / "carla" / script
    if direct:
        args[args.index("--carla-root") + 1] = str(server)
    server.write_text('#!/bin/sh\necho "server $CUDA_VISIBLE_DEVICES $*"\n', encoding="utf-8")
    server.chmod(0o755)
    (tmp_path / "leaderboard_evaluator.py").write_text(
        """import os, subprocess, sys
print("worker", os.environ["CUDA_VISIBLE_DEVICES"])
rank = sys.argv[sys.argv.index("--gpu-rank") + 1]
assert sys.argv[sys.argv.index("--timeout") + 1] == "135.0"
subprocess.run([os.environ["CARLA_ROOT"] + "/CarlaUE4.sh", "-RenderOffScreen", "-nosound",
                "-graphicsadapter=" + rank], start_new_session=True, check=True)
print("CUBLAS_STATUS_ALLOC_FAILED", file=sys.stderr)
""", encoding="utf-8")
    assert runner.main(args) == 1
    directory = tmp_path / "output" / "attempts" / "probe"
    log = (directory / "runner.log").read_text(encoding="utf-8")
    assert f"worker {vad}" in log
    expected = f"server {carla} -RenderOffScreen -nosound -graphicsadapter={adapter} -quality-level=Epic"
    assert expected in log.splitlines()
    assert _ledger(tmp_path)["failure_origin"] == "infra_oom"


@pytest.mark.parametrize("carla,vad", [(0, 1), (1, 0)])
def test_node007_leaves_gpu_zero_reserved(tmp_path, monkeypatch, capsys, carla, vad):
    args = _campaign_args(tmp_path, carla_idx=carla, vad_idx=vad)
    monkeypatch.setattr(runner.socket, "gethostname", lambda: "node007")
    with pytest.raises(SystemExit):
        runner.main(args)
    assert "GPU 0 is reserved" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("job,gpus,carla,vad,error", [
    ("", "2", 0, 1, "GPU 0 is reserved"),
    ("42", "", 1, 0, "GPU 0 is reserved"),
    ("42", "1, 0, 3", 1, 2, "GPU 0 is reserved"),
    ("42", " , ", 0, 1, "GPU 0 is reserved"),
    ("42", "2", 0, 1, "logical CUDA indices"),
    ("42", "2", 1, 0, "logical CUDA indices"),
])
def test_node007_rejects_invalid_lease_or_indices(tmp_path, monkeypatch, capsys, job, gpus, carla, vad, error):
    monkeypatch.setattr(runner.socket, "gethostname", lambda: "node007")
    monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setenv("SLURM_JOB_GPUS", gpus)
    with pytest.raises(SystemExit):
        runner.main(_campaign_args(tmp_path, carla_idx=carla, vad_idx=vad))
    assert error in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("leased,reserved", [(True, 0), (True, 1), (False, 2)])
def test_node007_refuses_reserved_uuid_before_launch(tmp_path, monkeypatch, progress, leased, reserved):
    monkeypatch.setattr(runner.socket, "gethostname", lambda: "node007.cluster")
    carla, vad = (0, 1) if leased else (1, 2)
    if leased:
        monkeypatch.setenv("SLURM_JOB_ID", "42")
        monkeypatch.setenv("SLURM_JOB_GPUS", "1, 3")
    sample = {carla: ("GPU-C", 42), vad: ("GPU-V", 55)}
    sample[reserved] = ("GPU-31a0d7b1-7064-4a67-c0d3-11a920dd2e20", 0)
    monkeypatch.setattr(runner, "_gpu_snapshot", lambda: sample)
    with pytest.raises(RuntimeError, match="Refusing to run on reserved node007 physical GPU 0"):
        runner.main(_campaign_args(tmp_path, carla_idx=carla, vad_idx=vad))
    assert not (tmp_path / "output" / "attempts").exists()


def _simulate_worker(monkeypatch, *, started, completed):
    """Run the real polling loop on virtual time with private evaluator and CARLA groups."""
    state = SimpleNamespace(seconds=0, samples=[], stopped=set())

    def advance(seconds):
        state.seconds += seconds
        assert state.seconds < 90, "watchdog did not stop the stalled worker"

    def snapshot():
        state.samples.append(state.seconds)
        used = 4321 if 10 <= state.seconds < 20 else 2345
        return {0: ("GPU-C", used), 1: ("GPU-V", 1234)}

    def killpg(pid, sig):
        if pid in state.stopped:
            raise ProcessLookupError
        if sig == signal.SIGTERM:
            state.stopped.add(pid)

    def launch(command, **kwargs):
        assert kwargs["start_new_session"]
        state.command, state.popen_kwargs = command, kwargs
        directory = Path(_arg(command, "--checkpoint")).parent
        (directory / "carla" / "carla.pgid").write_text("49102", encoding="utf-8")
        if started:
            (directory / "runner.log").write_text("> Running the route\n", encoding="utf-8")
        else:
            _write(directory / "telemetry" / (NAME + "_telemetry.json"), dict(steps=[]))
        if completed:
            _episode(directory)

        def poll():
            if 49101 in state.stopped:
                return -signal.SIGTERM
            return 0 if completed and state.seconds >= 22 else None

        return SimpleNamespace(pid=49101, poll=poll, wait=poll)

    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: state.seconds, sleep=advance))
    monkeypatch.setattr(runner, "_gpu_snapshot", snapshot)
    monkeypatch.setattr(runner.socket, "gethostname", lambda: "huiwei-Super-Server")
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    return state


@pytest.mark.parametrize("pool_args", [[], ["--pool-size-mb", "600"]])
def test_single_gpu_engine_and_provenance(tmp_path, monkeypatch, progress, pool_args):
    state = _simulate_worker(monkeypatch, started=True, completed=True)
    args = _campaign_args(tmp_path, gpu_mode="single") + pool_args
    assert runner.main(args) == 0
    assert "cwd" not in state.popen_kwargs
    row = _ledger(tmp_path)
    assert row["failure_origin"] == "completed"
    assert row["physical_gpu_uuid"] == row["carla_gpu_uuid"] == row["vad_gpu_uuid"] == "GPU-C"
    assert row["gpu_mode"] == "single" and row["vulkan_adapter"] == 1
    assert row["vram_peak_mb"] == 4321
    assert 10 in state.samples and 20 in state.samples
    directory = tmp_path / "output" / "attempts" / "probe"
    assert "r.Streaming.PoolSize=600" in (directory / "Engine.ini").read_text(encoding="utf-8")
    shim = (directory / "carla" / "CarlaUE4.sh").read_text(encoding="utf-8")
    assert "Engine.ini" in shim and "-quality-level=Epic" in shim
    assert _read(progress) == dict(current=1, total=1, unit="episode")


def test_node007_single_gpu_lease_native_epic(tmp_path, monkeypatch, progress):
    state = _simulate_worker(monkeypatch, started=True, completed=True)
    monkeypatch.setattr(runner.socket, "gethostname", lambda: "node007")
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("SLURM_JOB_GPUS", " 2 ")
    monkeypatch.chdir(tmp_path)
    wrapper = tmp_path / "b2d_vad_py38"
    wrapper.touch()
    evaluator = tmp_path / "Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py"
    evaluator.parent.mkdir(parents=True)
    evaluator.touch()
    args = _campaign_args(tmp_path, gpu_mode="single")
    index = args.index("--evaluator")
    del args[index:index + 2]  # Use the default path relative to Bench2Drive.

    def bind(sock, address):
        if address[1] in (21401, 8500):  # Busy stream and traffic manager ports.
            raise OSError("Address already in use")

    monkeypatch.setattr(runner.socket.socket, "bind", bind)
    assert runner.main(args + ["--python-bin", str(wrapper), "--b2d-root", "Bench2Drive",
                               "--pool-size-mb", "0"]) == 0
    assert state.command[0] == str(wrapper)
    assert state.popen_kwargs["cwd"] == str(tmp_path / "Bench2Drive")
    assert state.popen_kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert _arg(state.command, "--gpu-rank") == "0"
    assert _arg(state.command, "--port") == "21402"
    assert _arg(state.command, "--traffic-manager-port") == "8501"
    directory = tmp_path / "output" / "attempts" / "probe"
    assert not (directory / "Engine.ini").exists()
    assert "-EngineIni=" not in (directory / "carla" / "CarlaUE4.sh").read_text(encoding="utf-8")
    renderer = dict(render_flags="-RenderOffScreen -nosound -quality-level=Epic",
                    gpu_mode="single", pool_size_mb=0)
    assert _ledger(tmp_path)["renderer_digest"] == sha256(runner._canonical(renderer)).hexdigest()


@pytest.mark.parametrize("overrides,rpc,tm", [
    (["--port", "8300"], "8300", "8303"),
    (["--tm-port", "21201"], "21202", "21201"),
    (["--port", "25000", "--tm-port", "9000"], "25000", "9000"),
])
def test_dynamic_ports_respect_explicit_overrides(tmp_path, monkeypatch, progress, overrides, rpc, tm):
    state = _simulate_worker(monkeypatch, started=True, completed=True)
    probed = []
    monkeypatch.setattr(runner.socket.socket, "bind", lambda sock, addr: probed.append(addr[1]))
    args = _campaign_args(tmp_path, gpu_mode="single", carla_idx=1)
    assert runner.main(args + overrides) == 0
    assert _arg(state.command, "--port") == rpc
    assert _arg(state.command, "--traffic-manager-port") == tm
    assert all(int(value) not in probed for value in overrides[1::2])


@pytest.mark.parametrize("started,deadline", [(False, 5), (True, 25)])
def test_startup_and_wall_watchdogs_stop_only_own_groups(tmp_path, monkeypatch, progress, started, deadline):
    state = _simulate_worker(monkeypatch, started=started, completed=False)
    args = _campaign_args(tmp_path) + ["--startup-timeout-s", "5", "--episode-timeout-s", "25"]
    assert runner.main(args) == 1
    assert state.stopped == {49101, 49102}
    row = _ledger(tmp_path)
    assert row["failure_origin"] == "infra_timeout"
    assert row["carla_gpu_uuid"] == "GPU-C" and row["vad_gpu_uuid"] == "GPU-V"
    assert deadline <= row["elapsed_s"] < deadline + 5


def test_cancellation_reaps_server_and_logs_terminal_attempt(tmp_path, monkeypatch, progress):
    state = _simulate_worker(monkeypatch, started=True, completed=False)
    prior = signal.getsignal(signal.SIGTERM)

    def request_cancel(seconds):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    monkeypatch.setattr(runner.time, "sleep", request_cancel)
    assert runner.main(_campaign_args(tmp_path)) == 130
    assert signal.getsignal(signal.SIGTERM) == prior
    assert state.stopped == {49101, 49102}
    row = _ledger(tmp_path)
    assert row["terminal_or_cancelled"] == row["failure_origin"] == "cancelled"
    assert not row["selected"]
