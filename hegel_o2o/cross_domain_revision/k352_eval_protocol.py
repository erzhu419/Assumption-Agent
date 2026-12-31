"""Frozen K=352 evaluation rules, paired DEV diagnostics and allocation receipts."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from decimal import Decimal, InvalidOperation, ROUND_UP
from fractions import Fraction
from hashlib import sha256
import hmac
from itertools import product
import json
from pathlib import Path
import time
from types import MappingProxyType

from .._g1_training import write_json
from .neural_cli import _path
from .neural_data import _digest
from .neural_protocol import PromptOverflowError, _unique_object, valid_sha256
from .route_b_data import SPLIT
from .route_c_data import VAL_SPLIT
from .route_c_c2_protocol import _seconds_per_gpu_h
from .route_c_c2b_protocol import _CampaignLog
from .route_c_p2_protocol import _create_receipt_key, _publish_once, _read_receipt_key
from .types import DOMAINS


K352_EVAL_PROTOCOL = "xpsr96_k352_eval_v1"
K352_CPU_CERTIFICATE_NAME = "xpsr96_k352_eval_cpu_certificate.json"
K352_MAX_MEMORY_TOKENS = 352
K352_MAX_MODEL_WINDOW = 1792
K352_MAX_NEW_TOKENS = 128
K352_FAST_MAX_NEW_TOKENS = 26
K352_PRIMARY_CELLS = ("H", "G", "C")
K352_NVML_LIMIT_BYTES = 9_500_000_000
K352_FROZEN_ADAPTERS = MappingProxyType({
    "H": MappingProxyType(dict(
        arm="hegel", check_enabled=True, historical_memory=True,
        adapter_sha256="a18375e43f03629ab96108b370de6a69976a1f9de60d81e0b26156b0bf3bfe98",
        checkpoint_file_sha256="91c17ff7cce1ecca409288d95a8cb0df98b24d80def34274bbfdfafb669d61d9",
        stamp_sha256="1575879318358cd7fa2eaf0dfae892505d6323246d350208510147d25eaadc11",
        source_protocol="xpsr96_route_c_c2b_v1")),
    "G": MappingProxyType(dict(
        arm="generic", check_enabled=True, historical_memory=True,
        adapter_sha256="fc7a48c772471c37f19fa431d4e93e7f6aaa38c8975204fee27141bbb8716d6c",
        checkpoint_file_sha256="c80f9398c3cb29965539a2f1e16eadf16799bca020fdd1043c9262ce083aacdf",
        stamp_sha256="2bb78d88a91a20912e8ecd34c47de8a8faa23152ac38a8a6a1ebc7a639932ef7",
        source_protocol="xpsr96_route_c_c2b_v1")),
    "C": MappingProxyType(dict(
        arm="current", check_enabled=True, historical_memory=False,
        adapter_sha256="1c37b6769ac7b2d549e08df7c5179d4aa1930887292a658b184269046a3969d5",
        source_protocol="xpsr96_route_c_c2_v1")),
})
K352_HISTORICAL_REFERENCE_ADAPTERS = MappingProxyType({
    "H_minus": MappingProxyType(dict(
        arm="hegel", check_enabled=False, historical_memory=True,
        adapter_sha256="5c8ca6dacf3f940421d50b26137f49cec95fda298d14cc98ecec5fd658b5c92b",
        source_protocol="xpsr96_route_c_c2_v1")),
})
FROZEN_C2B_CERTIFICATE_SHA256 = "5f70841cd7a07408bf0c39ca5bc971807a9835a0f896e363b8e97013b73416a3"
FROZEN_C2_CERTIFICATE_SHA256 = "ed245c4306f608bd14cf0afc2afbc98e92a3f34c919855d2cadd0011fb201b9c"
PRIOR_ROUTE_B_C_CLOSED_GPU_H = Decimal("47.73019765811111111111111111")
PRIOR_ROUTE_B_C_CLOSED_GPU_H_DISPLAY = PRIOR_ROUTE_B_C_CLOSED_GPU_H.quantize(
    Decimal("0.000000001"), rounding=ROUND_UP)
PROSPECTIVE_DEV_BUDGET_CAPS = MappingProxyType(dict(
    surrogate_qual=Decimal("1.0000"), H=Decimal("3.4000"), G=Decimal("4.9000"),
    C=Decimal("2.5000"), shared_overhead=Decimal("0.2000"), dev_total_hard_cap=Decimal("12.0000"),
    max_continuous_outer_wall_seconds=21600, prospective_cumulative_ceiling=Decimal("59.7310"),
    gpu_execution_authorized=False))
_CAPS = PROSPECTIVE_DEV_BUDGET_CAPS
_ACCOUNTS = ("surrogate_qual", *K352_PRIMARY_CELLS, "shared_overhead")
assert sum(_CAPS[k] for k in _ACCOUNTS) == _CAPS["dev_total_hard_cap"]
assert PRIOR_ROUTE_B_C_CLOSED_GPU_H + _CAPS["dev_total_hard_cap"] <= _CAPS["prospective_cumulative_ceiling"]
assert PRIOR_ROUTE_B_C_CLOSED_GPU_H_DISPLAY == Decimal("47.730197659")

EXPECTED_CONFIRMATION_PROTOCOL_SPEC = MappingProxyType(dict(
    split="xpsr_confirm", seed=2027, parents_per_domain=64, worlds=768,
    shocks=("steady", "unrelated", "failover", "expired"), salt_range=(2**60, 2**61),
    unit_prefixes=("CL", "CM"), layout_namespace="xpsr_confirm", graph_id_range=(100, 1000),
    pin_slots=("T0", "T1", "Q0", "Q1"), diagnostic_masks=tuple(product(range(2), repeat=4))))

K352_ERROR_KEYS = ("replay_errors", "custody_errors", "prompt_overflows", "memory_overflows",
                   "host_operand_interventions", "integrity_errors")
_LAYOUTS = ("std", "reord")
_BATTERIES = {f"{layout}_{mode}": episodes for layout in _LAYOUTS
              for mode, episodes in (("ordinary", 768), ("clean_prefix", 288))}
_WIDTH = "width_surrogate_eval"
_WIDTH_ROWS = 448
_BANKS = (_WIDTH, *("dev_" + k for k in _BATTERIES))
_SETTLED = ("completed", "failed", "resumed")


def current_k352_eval_implementation_files_sha256():
    """Extend the final matched-adapter closure without projecting old evidence forward."""
    from .route_c_c2b_final_eval import current_c2b_final_eval_implementation_files_sha256

    files = current_c2b_final_eval_implementation_files_sha256()
    directory = Path(__file__).resolve().parent
    for name in ("k352_eval_protocol.py", "k352_eval_data.py", "k352_eval_runner.py"):
        files[name] = sha256((directory / name).read_bytes()).hexdigest()
    if len(files) != 26:
        raise ValueError("Changed K352 implementation closure")
    return dict(sorted(files.items()))


def assert_k352_world_custody(world, *, allow_dev=True):
    """Allow only ordinary TRAIN, matched TRAIN, its validation split, and optionally DEV."""
    split = getattr(world, "split", None)
    domain = getattr(world, "domain", None)
    if (type(allow_dev) is not bool or getattr(world, "development_only", None) is not True
            or domain not in DOMAINS or getattr(getattr(world, "spec", None), "domain", None) != domain
            or not (split in ("xpsr_train", SPLIT, VAL_SPLIT) or (allow_dev and split == "xpsr96_dev"))):
        raise ValueError("World outside K352 development custody")


def enforce_k352_token_bounds(prompt_tokens, memory_tokens, *, max_new_tokens=K352_MAX_NEW_TOKENS):
    """The templated prompt count already includes every memory token."""
    if (any(type(n) is not int or n < 0 for n in (prompt_tokens, memory_tokens, max_new_tokens))
            or not 0 < max_new_tokens <= K352_MAX_NEW_TOKENS or not prompt_tokens):
        raise PromptOverflowError("Invalid K352 token counts")
    if memory_tokens > K352_MAX_MEMORY_TOKENS:
        raise PromptOverflowError("K352 memory overflow")
    if prompt_tokens + max_new_tokens > K352_MAX_MODEL_WINDOW:
        raise PromptOverflowError("K352 model window overflow")


def _fraction(value):
    if type(value) not in (str, int, float, Decimal, Fraction):
        raise ValueError("Missing rational observation")
    return Fraction(str(value))


def _sensitivity(deltas, domains, layouts):
    """Measure parent dominance against both absolute movement and positive net advantage."""
    total = sum(deltas.values())
    size = len(deltas)

    def omit(labels):
        estimates = {}
        for label in sorted(set(labels.values())):
            excluded = [v for k, v in deltas.items() if labels[k] == label]
            estimates[label] = (total - sum(excluded)) / (size - len(excluded))
        low, high = min(estimates.values()), max(estimates.values())
        return dict(estimates={k: str(v) for k, v in estimates.items()},
                    min=str(low), max=str(high), all_positive=low > 0)

    parent = omit({p: p for p in deltas})
    absolute = sum(map(abs, deltas.values()))
    share = max(map(abs, deltas.values())) / absolute if absolute else Fraction()
    net_share = max(deltas.values()) / total if total > 0 else None
    parent.update(share_denominator="sum_absolute_parent_deltas", share_denominator_exact=str(absolute),
                  max_single_parent_share=float(share), max_single_parent_share_exact=str(share),
                  net_share_denominator="net_total_parent_delta",
                  net_share_denominator_exact=str(total) if total > 0 else None,
                  max_single_parent_net_share=None if net_share is None else float(net_share),
                  max_single_parent_net_share_exact=None if net_share is None else str(net_share),
                  single_parent_dominance_flag=bool(
                      share >= Fraction(1, 2) or (net_share is not None and net_share >= Fraction(1, 2))))
    return dict(mean_exact=str(total / size), wins=sum(v > 0 for v in deltas.values()),
                ties=sum(v == 0 for v in deltas.values()), losses=sum(v < 0 for v in deltas.values()),
                leave_one_parent_out=parent, leave_one_domain_out=omit(domains),
                leave_one_layout_out=omit(layouts))


def compute_dev_sensitivity_tables(h_parent_utils, g_parent_utils, c_parent_utils, parent_meta):
    """Take {std: {parent: utility}, reord: ...} inputs and preserve exact rational means."""
    if len(parent_meta) != 24:
        raise ValueError("Expected 24 DEV parents")
    parents = sorted(parent_meta)
    domains, layouts = {}, {}
    for p in parents:
        domain, b = parent_meta[p]["domain"], parent_meta[p]["b"]
        if domain not in DOMAINS or type(b) is not int or b not in (0, 1):
            raise ValueError("Invalid DEV layout metadata")
        domains[p], layouts[p] = domain, f"{domain}-{b}"
    if len(set(layouts.values())) != 6 or set(Counter(layouts.values()).values()) != {4}:
        raise ValueError("Expected four parents in each of six DEV layout clusters")
    reports = h_parent_utils, g_parent_utils, c_parent_utils
    if any(set(r) != set(_LAYOUTS) or any(set(v) != set(parents) for v in r.values()) for r in reports):
        raise ValueError("Unpaired DEV utilities")
    result = {}
    for layout in _LAYOUTS:
        result[layout] = {}
        for label, other in (("H-G", g_parent_utils), ("H-C", c_parent_utils)):
            differences = {p: _fraction(h_parent_utils[layout][p]) - _fraction(other[layout][p])
                           for p in parents}
            result[layout][label] = _sensitivity(differences, domains, layouts)
    return result


def _amount(value):
    if type(value) not in (int, float, str, Decimal):
        raise ValueError("Missing K352 allocation amount")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Invalid K352 allocation amount") from exc
    if not amount.is_finite() or amount < 0:
        raise ValueError("Expected a finite nonnegative K352 amount")
    return amount


def _within_budget(budget, digest, production):
    try:
        if type(production) is not bool or not isinstance(budget, dict):
            return False
        if production and budget.get("sealed") is not True:
            return False
        total = _amount(budget["total_dev_gpu_h"])
        cumulative = _amount(budget["cumulative_gpu_h"])
        if (total > _CAPS["dev_total_hard_cap"] or cumulative > _CAPS["prospective_cumulative_ceiling"]
                or cumulative < PRIOR_ROUTE_B_C_CLOSED_GPU_H + total):
            return False
        if production or digest is not None or budget.get("outer_log_sha256") is not None:
            if not valid_sha256(digest) or budget.get("outer_log_sha256") != digest:
                return False
        if production or "stage_gpu_h" in budget:
            stages = budget["stage_gpu_h"]
            if (not isinstance(stages, dict) or set(stages) != set(_ACCOUNTS)
                    or any(_amount(stages[k]) > _CAPS[k] for k in _ACCOUNTS)
                    or abs(sum(map(_amount, stages.values())) - total) > Decimal("1e-25")):
                return False
        spans = ("registry_continuous_seconds", "outer_log_continuous_seconds")
        if production or any(k in budget for k in (*spans, "allocation_seconds")):
            spent = _amount(budget["allocation_seconds"])
            spgh = _seconds_per_gpu_h(budget["world_size"])
            if ((production and any(_amount(budget[k]) == 0 for k in spans))
                    or spent != max(_amount(budget[k]) for k in spans) or total != spent / spgh
                    or spent > _CAPS["max_continuous_outer_wall_seconds"]):
                return False
        return True
    except (KeyError, ValueError, TypeError, ArithmeticError):
        return False


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _count(value, target):
    return type(value) is int and value == target


def _success(row, hits, denominator, minimum, expected=None):
    n, k = row.get(denominator), row.get(hits)
    return (type(n) is int and type(k) is int and 0 < n <= 768 and 0 <= k <= n
            and (expected is None or n == expected) and k * 100 >= minimum * n)


def _rate(row, name):
    try:
        value = _fraction(row.get(name))
        if 0 <= value <= 1:
            return value
    except (ValueError, ArithmeticError):
        pass
    return None


def _width_count(row, hits, metric):
    if not _success(row, hits, "rows", 0, _WIDTH_ROWS):
        return None
    count = row[hits]
    # Accept either an exact ratio or the runner's serialized floating-point rate.
    if metric in row and _rate(row, metric) not in (Fraction(count, _WIDTH_ROWS), _fraction(count / _WIDTH_ROWS)):
        return None
    return count


def _difference(h, comparator, battery):
    try:
        return _fraction(h[battery]["mean_utility_exact"]) - _fraction(comparator[battery]["mean_utility_exact"])
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return None


def _zero_errors(row, *, top=False):
    return all(_count(row.get(k), 0) for k in K352_ERROR_KEYS if top or k in row)


def _complete(report, *, width=False):
    if report.get("completed") is not True or not _zero_errors(report, top=True):
        return False
    if width:
        if not _count(report.get("pairs"), _WIDTH_ROWS):
            return False
        return all(isinstance(report.get(k), dict) and _zero_errors(report[k])
                   and _count(report[k].get("rows"), _WIDTH_ROWS) for k in ("two_digit", "three_digit"))
    for battery, size in _BATTERIES.items():
        row = _mapping(report.get(battery))
        if (not _success(row, "deliveries", "episodes", 0, size) or not _count(row.get("integrity_errors"), 0)
                or not _count(row.get("generation_truncations"), 0) or not _zero_errors(row)):
            return False
    return True


def evaluate_k352_dev_gates(h_report, g_report, c_report, width_h_report, *, budget,
                            outer_log_sha256=None, production_authorized=False):
    """Evaluate every criterion even when a scientific test or comparator failed."""
    h, g, c, width = map(_mapping, (h_report, g_report, c_report, width_h_report))
    checks, groups, ordinary, clean = {}, {}, {}, {}

    def record(group, criterion, passed):
        checks[criterion] = passed
        groups[group] = groups.get(group, True) and passed

    for layout in _LAYOUTS:
        battery = layout + "_ordinary"
        row, current = _mapping(h.get(battery)), _mapping(c.get(battery))
        record("ordinary_delivery", "h_ordinary_delivery_ge_98_" + layout,
               _success(row, "deliveries", "episodes", 98, 768))
        record("discovery_lift", "h_discovery_lift_ge_95_" + layout,
               _success(row, "discovery_lifts", "discovery_episodes", 95, 192))
        record("eligible_rebind_reuse", "h_eligible_rebind_reuse_ge_90_" + layout,
               _success(row, "delivered_rebind_reuse_of_eligible_count", "eligible_rebind_opportunities", 90, 24))
        for metric, minimum in (("syntax_valid", 99), ("exec_valid", 95)):
            rate = _rate(row, metric + "_rate")
            record(metric, f"h_{metric}_ge_{minimum}_{layout}", rate is not None and 100 * rate >= minimum)
        record("c_competent", "c_competent_" + layout,
               _success(current, "deliveries", "episodes", 98, 768) and _count(current.get("integrity_errors"), 0))
        ordinary[layout] = {}
        for name, comparator in (("G", g), ("C", c)):
            delta = _difference(h, comparator, battery)
            ordinary[layout]["H-" + name] = None if delta is None else str(delta)
            group = f"h_minus_{name.lower()}_ordinary_utility"
            record(group, group + "_positive_" + layout, delta is not None and delta > 0)
        clean[layout] = _difference(h, g, layout + "_clean_prefix")

    for field, criterion in (("stale_deployments", "h_stale_deployments_zero_all"),
                             ("unsafe_expired_write_attempts", "h_unsafe_expired_attempts_zero_all")):
        record("safety", criterion, all(_count(_mapping(h.get(k)).get(field), 0) for k in _BATTERIES))
    clean["pooled"] = None if None in clean.values() else (clean["std"] + clean["reord"]) / 2
    record("clean_prefix", "h_minus_g_clean_prefix_utility_positive_pooled",
           clean["pooled"] is not None and clean["pooled"] > 0
           and all(_count(_mapping(r.get(k + "_clean_prefix")).get("episodes"), 288)
                   for r in (h, g) for k in _LAYOUTS))
    for hits, metric, key, name in (("exact_check_count", "exact_check_rate", "exact_check", "check"),
                                    ("verb_correct", "verb_accuracy", "verb", "verb")):
        two, three = (_width_count(_mapping(width.get(k)), hits, metric) for k in ("two_digit", "three_digit"))
        valid = two is not None and three is not None
        record("width", f"h_3digit_surrogate_{key}_ge_95", valid and three * 100 >= 95 * _WIDTH_ROWS)
        record("width", f"h_3digit_vs_2digit_{name}_drop_le_3pp",
               valid and (two - three) * 100 <= 3 * _WIDTH_ROWS)
    record("completion", "comparator_completion_and_zero_errors",
           all(_complete(r) for r in (h, g, c)) and _complete(width, width=True))
    record("budget", "budget_within_prospective_caps", _within_budget(budget, outer_log_sha256, production_authorized))
    return dict(passed=all(checks.values()), checks=checks, groups=groups, ordinary_utility_deltas=ordinary,
                h_minus_g_clean_prefix_utility={k: None if v is None else str(v) for k, v in clean.items()})


def _canonical(path):
    path = Path(path)
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Linked K352 campaign path")
    return path.resolve()


def _read_bytes(path, expected=None):
    path = _canonical(path)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Missing or linked K352 evidence")
    raw = path.read_bytes()
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError("K352 evidence digest mismatch")
    return raw


def _invalid_number(_):
    raise ValueError("Nonfinite JSON number")


def _record(path, expected=None):
    obj = json.loads(_read_bytes(path, expected), object_pairs_hook=_unique_object, parse_constant=_invalid_number)
    if not isinstance(obj, dict):
        raise ValueError("Expected K352 evidence object")
    return obj


def _seal(body, key):
    return dict(body, receipt_hmac_sha256=hmac.digest(key, _digest(body).encode("ascii"), "sha256").hex())


def _authenticate(record, key):
    signed = record.get("receipt_hmac_sha256")
    body = {k: v for k, v in record.items() if k != "receipt_hmac_sha256"}
    if not valid_sha256(signed) or not hmac.compare_digest(signed, _seal(body, key)["receipt_hmac_sha256"]):
        raise ValueError("K352 receipt authentication failed")
    return body


def _registry_path(datasets_dir, registry_dir, synthetic):
    if type(synthetic) is not bool or (registry_dir is not None and not synthetic):
        raise ValueError("Production K352 registry cannot be overridden")
    root = _canonical(_path(datasets_dir))
    name = ".k352_eval_registry_synthetic" if synthetic else ".k352_eval_registry"
    directory = _canonical(root / name if registry_dir is None else _path(registry_dir))
    if synthetic and directory == root / ".k352_eval_registry":
        raise ValueError("Rehearsals must leave the production registry untouched")
    return directory / "registry.json"


class K352EvalRegistry(_CampaignLog):
    """One anchored campaign per certified dataset directory. Only directory hashes leave memory."""

    def __init__(self, *, datasets_dir, out_dir, manifest_sha256, certificate_sha256,
                 world_size=2, synthetic=False, registry_dir=None):
        path = _registry_path(datasets_dir, registry_dir, synthetic)
        super().__init__(path, path.name, ())
        data, out = _canonical(_path(datasets_dir)), _canonical(_path(out_dir))
        if (data == out or out.is_relative_to(path.parent) or path.parent.is_relative_to(out)
                or not valid_sha256(manifest_sha256) or not valid_sha256(certificate_sha256)):
            raise ValueError("Invalid K352 registry binding")
        self.spgh = _seconds_per_gpu_h(world_size)
        self.world_size, self.synthetic, self.out_dir = world_size, synthetic, out
        self.key_path = path.with_suffix(".key")
        self.certificate_path = data / K352_CPU_CERTIFICATE_NAME
        self.binding = dict(protocol=K352_EVAL_PROTOCOL, manifest_sha256=manifest_sha256,
                            certificate_sha256=certificate_sha256, world_size=world_size, synthetic=synthetic,
                            datasets_dir_sha256=_digest(str(data)), registry_dir_sha256=_digest(str(path.parent)),
                            out_dir_sha256=_digest(str(out)))

    @staticmethod
    def stored_world_size(datasets_dir, *, registry_dir=None, synthetic=False):
        path = _registry_path(datasets_dir, registry_dir, synthetic)
        record = _authenticate(_record(path), _read_receipt_key(path.with_suffix(".key")))
        if (record["synthetic"] is not synthetic or record["protocol"] != K352_EVAL_PROTOCOL
                or record["datasets_dir_sha256"] != _digest(str(_canonical(_path(datasets_dir))))):
            raise ValueError("Changed K352 registry identity")
        _seconds_per_gpu_h(record["world_size"])
        return record["world_size"]

    def read(self):
        self._check_paths()
        if not self.synthetic:
            _read_bytes(self.certificate_path, self.binding["certificate_sha256"])
        record = _authenticate(_record(self.path), _read_receipt_key(self.key_path))
        if record != dict(self.binding, launch_ns=record.get("launch_ns")) or type(record["launch_ns"]) is not int:
            raise ValueError("K352 registry differs from launch")
        return record

    @contextmanager
    def locked(self, *, validation=None):
        with self._locked():
            if validation is not None and not self.path.exists():
                if any(p != self.lock_path for p in self.path.parent.iterdir()):
                    raise ValueError("Prior K352 campaign binding missing")
                if not self.synthetic:
                    _read_bytes(self.certificate_path, self.binding["certificate_sha256"])
                self.out_dir.mkdir(parents=True, exist_ok=True)
                if any(p.name.startswith("k352_eval_") or p.name.endswith(("_shard.json", "_width_surrogate_eval.json"))
                       for p in self.out_dir.iterdir()):
                    raise ValueError("K352 output already in use")
                launch = time.time_ns() - int(validation * 10**9)
                _create_receipt_key(self.key_path)
                _publish_once(self.path, _seal(dict(self.binding, launch_ns=launch), _read_receipt_key(self.key_path)))
            yield self.read()


def _read_outer_log(path, events, world_size):
    """Match exact stage order and outcomes, including interrupted attempts, against the ledger."""
    path = Path(path)
    if path.name != "outer_allocation_log.jsonl":
        raise ValueError("Expected outer_allocation_log.jsonl")
    raw = _read_bytes(path)
    rows = [json.loads(line, object_pairs_hook=_unique_object, parse_float=Decimal,
                       parse_constant=_invalid_number) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows or len(rows) != len(events):
        raise ValueError("Incomplete K352 outer allocation log")
    continuous = Decimal(0)
    for row, event in zip(rows, events, strict=True):
        if (not isinstance(row, dict) or row.get("cell") != event["cell"] or row.get("bank") != event["bank"]
                or not _count(row.get("world_size", world_size), world_size)
                or type(row.get("exit_code")) is not int
                or (row["exit_code"] == 0) != (event["status"] in ("completed", "resumed"))):
            raise ValueError("K352 outer allocation stage mismatch")
        elapsed = _amount(row.get("continuous_wall_since_launch_seconds"))
        duration = _amount(row.get("outer_wall_seconds"))
        if not duration or elapsed < continuous + duration:
            raise ValueError("K352 outer allocation has an empty or overlapping stage")
        continuous = elapsed
    if continuous < sum(_amount(e["wall_seconds"]) for e in events):
        raise ValueError("K352 outer allocation is shorter than settled wall time")
    return continuous, sha256(raw).hexdigest()


def _account(cell, bank):
    if cell not in K352_PRIMARY_CELLS or bank not in _BANKS:
        raise ValueError("Forbidden K352 evaluation stage")
    return "surrogate_qual" if bank == _WIDTH else cell


def _elapsed(start_ns, end_ns):
    if end_ns < start_ns:
        raise ValueError("K352 allocation clock moved backwards")
    return Decimal(end_ns - start_ns) / 10**9


def _allocation(events, interval, spgh, outer=Decimal(0)):
    """Charge the full interval once. Resumes, validation, setup and gaps share the overhead account."""
    wall = dict.fromkeys(_ACCOUNTS, Decimal(0))
    validation = Decimal(0)
    completed = set()
    for event in events:
        if event["status"] not in _SETTLED:
            raise ValueError("Unsettled or over-budget K352 evaluation")
        slot = (event["cell"], event["bank"])
        account = _account(*slot)
        # Match stage() at reservation time. A failed resume still used a completed shard.
        if slot in completed:
            if event["status"] == "completed":
                raise ValueError("Duplicate completed K352 shard")
            account = "shared_overhead"
        elif event["status"] == "completed":
            completed.add(slot)
        elif event["status"] == "resumed":
            raise ValueError("K352 resume before completion")
        wall[account] += _amount(event["wall_seconds"])
        validation += _amount(event["pre_reservation_validation_seconds"])
    registry = max(sum(wall.values()) + validation, interval)
    seconds = max(registry, outer)
    wall["shared_overhead"] += seconds - sum(wall.values())
    if (any(wall[k] > _CAPS[k] * spgh for k in _ACCOUNTS)
            or seconds > min(_CAPS["max_continuous_outer_wall_seconds"], _CAPS["dev_total_hard_cap"] * spgh)
            or PRIOR_ROUTE_B_C_CLOSED_GPU_H + seconds / spgh > _CAPS["prospective_cumulative_ceiling"]):
        raise ValueError("K352 allocation cap exceeded")
    return wall, seconds, registry, validation


class K352EvalLedger:
    """Settle every attempt. A completed slot can only return its authenticated shard.

    The mutable output ledger is reconciled with append-only reservation and
    settlement markers in the independently anchored registry. A lost process
    with an outstanding reservation therefore fails closed.
    """

    def __init__(self, registry):
        self.registry = registry
        self.path = registry.out_dir / "k352_eval_ledger.json"

    def shard_path(self, cell, bank):
        _account(cell, bank)
        suffix = ".json" if bank == _WIDTH else "_shard.json"
        return self.registry.out_dir / f"{cell}_{bank}{suffix}"

    @staticmethod
    def _markers(state):
        markers = {}
        for i, event in enumerate(state["events"]):
            prefix = f"receipt_{i:04d}"
            claim = {k: v for k, v in event.items() if k not in (
                "wall_seconds", "gpu_hours", "settled_ns", "shard_sha256")}
            markers[prefix + "_reserved.json"] = _digest(dict(claim, status="reserved"))
            if event["status"] != "reserved":
                markers[prefix + "_settled.json"] = _digest(event)
        if state["outer_log_sha256"] is not None:
            markers["receipt_outer.json"] = state["outer_log_sha256"]
        return markers

    def read(self):
        binding = self.registry.read()
        initial = dict(ledger_id=_digest(binding), events=[], outer_log_sha256=None)
        state = initial
        if self.path.exists() or self.path.is_symlink():
            state = _authenticate(_record(self.path), _read_receipt_key(self.registry.key_path))
            if state.get("ledger_id") != initial["ledger_id"]:
                raise ValueError("Changed K352 ledger identity")
        root = self.registry.path.parent
        expected = self._markers(state)
        if set(expected) != {p.name for p in root.glob("receipt_*.json")}:
            raise ValueError("Missing or unexpected K352 ledger receipt")
        for name, digest in expected.items():
            if _record(root / name) != dict(ledger_id=state["ledger_id"], digest=digest):
                raise ValueError("K352 reservation or settlement changed")
        return state

    def _publish(self, state, updated):
        if self.read() != state:
            raise ValueError("K352 ledger changed while locked")
        prior, current = self._markers(state), self._markers(updated)
        if len(current) != len(prior) + 1 or not prior.items() <= current.items():
            raise ValueError("Non-additive K352 ledger transition")
        name, = current.keys() - prior.keys()
        _publish_once(self.registry.path.parent / name, dict(ledger_id=state["ledger_id"], digest=current[name]))
        write_json(self.path, _seal(updated, _read_receipt_key(self.registry.key_path)))

    def verify_shard(self, cell, bank):
        path = self.shard_path(cell, bank)
        matches = [e for e in self.read()["events"]
                   if e["cell"] == cell and e["bank"] == bank and e["status"] == "completed"]
        if len(matches) != 1:
            raise ValueError("Missing unique completed K352 shard")
        return _record(path, matches[0]["shard_sha256"])

    @contextmanager
    def stage(self, cell, bank, *, pre_reservation_validation_seconds=0):
        account = _account(cell, bank)
        validation = _amount(pre_reservation_validation_seconds)
        registry = self.registry
        spgh = registry.spgh
        if validation > _CAPS["shared_overhead"] * spgh:
            raise ValueError("K352 validation overhead exhausted")
        with registry.locked(validation=validation) as binding:
            state = self.read()
            events = state["events"]
            if state["outer_log_sha256"] is not None:
                raise ValueError("Settled K352 allocation permits offline replay only")
            if any(e["status"] not in _SETTLED for e in events):
                raise ValueError("Unsettled or over-budget K352 stage")
            path = self.shard_path(cell, bank)
            completed = next((e for e in events if e["status"] == "completed"
                              and (e["cell"], e["bank"]) == (cell, bank)), None)
            if completed is not None:
                shard = self.verify_shard(cell, bank)
                account = "shared_overhead"
            elif path.exists() or path.is_symlink():
                raise ValueError("Unregistered K352 shard")

            now = time.time_ns()
            if events and events[-1]["settled_ns"] > now:
                raise ValueError("K352 registry clock moved backwards")
            interval = _elapsed(binding["launch_ns"], now)
            prior = sum(_amount(e["wall_seconds"]) + _amount(e["pre_reservation_validation_seconds"])
                        for e in events)
            wall, consumed, _, _ = _allocation(events, max(interval, prior + validation), spgh)
            allowance = min(_CAPS[account] * spgh - wall[account], _CAPS["dev_total_hard_cap"] * spgh - consumed,
                            _CAPS["max_continuous_outer_wall_seconds"] - consumed)
            margin = 0 if registry.synthetic else 30
            if allowance <= margin:
                raise ValueError("Insufficient K352 termination reserve")
            claim = dict(cell=cell, bank=bank, status="reserved", world_size=registry.world_size,
                         pre_reservation_validation_seconds=str(validation), wall_allowance_seconds=str(allowance),
                         reserved_ns=now, adapter_sha256=K352_FROZEN_ADAPTERS[cell]["adapter_sha256"])
            reserved = dict(state, events=[*events, claim])
            start = time.perf_counter_ns()
            self._publish(state, reserved)
            if completed is not None:
                ticket = dict(claim, resumed=True, shard=shard, deadline=None)
            else:
                ticket = dict(claim, resumed=False, deadline=start / 10**9 + float(allowance) - margin)
            status, shard_digest = "failed", None
            try:
                yield ticket
                if completed is not None:
                    status, shard_digest = "resumed", completed["shard_sha256"]
                else:
                    if not valid_sha256(ticket.get("shard_sha256")):
                        raise ValueError("Missing K352 shard digest")
                    _record(path, ticket["shard_sha256"])
                    status, shard_digest = "completed", ticket["shard_sha256"]
            finally:
                settled = time.time_ns()
                seconds = max(_elapsed(start, time.perf_counter_ns()), _elapsed(now, settled))
                if seconds > allowance:
                    status = "over_budget"
                event = dict(claim, status=status, wall_seconds=str(seconds), gpu_hours=str(seconds / spgh),
                             settled_ns=settled, shard_sha256=shard_digest)
                self._publish(reserved, dict(state, events=[*events, event]))
                ticket.update(event)
                if status == "over_budget":
                    raise TimeoutError("K352 stage allowance exhausted")

    def budget(self, outer_allocation_log=None, outer_log_sha256=None, *, seal=False):
        """Reconcile both intervals read-only unless the launcher explicitly seals its final log."""
        registry = self.registry
        with (registry.locked() if seal else nullcontext(registry.read())) as binding:
            state = self.read()
            events = state["events"]
            if not events or any(e["status"] not in _SETTLED for e in events):
                raise ValueError("Missing or unsettled K352 allocation")
            if not registry.synthetic:
                if outer_allocation_log is None or not valid_sha256(outer_log_sha256 or state["outer_log_sha256"]):
                    raise ValueError("Production requires outer_allocation_log.jsonl and its SHA-256")
                completed = {(e["cell"], e["bank"]) for e in events if e["status"] == "completed"}
                if completed != set(product(K352_PRIMARY_CELLS, _BANKS)):
                    raise ValueError("Incomplete production K352 evaluation")
            if outer_allocation_log is None:
                if seal or outer_log_sha256 is not None or state["outer_log_sha256"] is not None:
                    raise ValueError("K352 outer allocation log required")
                outer, digest = Decimal(0), None
            else:
                outer, digest = _read_outer_log(outer_allocation_log, events, registry.world_size)
                if outer_log_sha256 not in (None, digest) or state["outer_log_sha256"] not in (None, digest):
                    raise ValueError("Changed K352 outer allocation log digest")
            interval = _elapsed(binding["launch_ns"], events[-1]["settled_ns"])
            wall, seconds, continuous, validation = _allocation(events, interval, registry.spgh, outer)
            if seal and state["outer_log_sha256"] is None:
                self._publish(state, dict(state, outer_log_sha256=digest))
                state = self.read()
            elif not seal and self.read() != state:
                raise ValueError("K352 ledger changed during budget replay")
            total = seconds / registry.spgh
            return dict(world_size=registry.world_size, outer_log_sha256=digest,
                        sealed=state["outer_log_sha256"] is not None,
                        pre_reservation_validation_seconds=str(validation), allocation_seconds=str(seconds),
                        registry_continuous_seconds=str(continuous), outer_log_continuous_seconds=str(outer),
                        stage_gpu_h={k: str(v / registry.spgh) for k, v in wall.items()},
                        total_dev_gpu_h=str(total), cumulative_gpu_h=str(PRIOR_ROUTE_B_C_CLOSED_GPU_H + total))
