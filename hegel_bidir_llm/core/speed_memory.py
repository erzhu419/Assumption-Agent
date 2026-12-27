"""Advisory memory from certified timings, independent of failure prescreening."""
from __future__ import annotations

from copy import deepcopy
from math import isclose, isfinite

from .positive_tree import improved_by_five_percent
from .types import TaskSpec


class SpeedMemory:
    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}

    def record_pass(
        self, task: TaskSpec, task_idx: int, schedule_sig: str | None,
        median_ms: float | None, incumbent_best_ms: float | None,
    ) -> None:
        if not schedule_sig or median_ms is None or median_ms <= 0 or not isfinite(median_ms):
            return
        family, regime = task.family, task.roofline_regime
        rule_id = f"{family}|{regime}|{schedule_sig}"
        node = self.nodes.get(rule_id)
        if incumbent_best_ms is not None and incumbent_best_ms > 0:
            anchor = incumbent_best_ms
            if node and improved_by_five_percent(median_ms, anchor):
                node["reversal_count"] += 1
                node["active_penalty"] *= 0.7
                return
        else:
            anchor = task.baseline_compile_ms
            if (not anchor or anchor <= 0 or not task.roofline_ms
                    or median_ms / task.roofline_ms <= 1.25):
                return

        ratio = median_ms / anchor
        if not isfinite(ratio) or (ratio < 1.10 and not isclose(ratio, 1.10, rel_tol=1e-14)):
            return
        if node is None:
            node = self.nodes[rule_id] = {
                "rule_id": rule_id, "family": family, "regime": regime, "schedule_sig": schedule_sig,
                "count": 0, "distinct_tasks": 0, "task_indices": [], "first_task_idx": task_idx,
                "last_task_idx": task_idx, "slow_ratio_sum": 0.0, "reversal_count": 0,
                "active_penalty": 1.0, "matches": 0,
            }
        if task_idx not in node["task_indices"]:
            node["task_indices"].append(task_idx)
            node["distinct_tasks"] += 1
        node["last_task_idx"] = task_idx
        node["count"] += 1
        node["slow_ratio_sum"] += ratio

    def advise(
        self, task: TaskSpec, schedule_sig_hint: str | None = None, max_chars: int = 140,
    ) -> tuple[str, tuple[str, ...]]:
        eligible = []
        for node in self.nodes.values():
            if (node["family"] != task.family or node["regime"] != task.roofline_regime
                    or node["distinct_tasks"] < 2 or node["active_penalty"] < 0.4):
                continue
            node["matches"] += 1
            if node["matches"] % 5:
                eligible.append(node)
        eligible.sort(key=lambda n: (n["schedule_sig"] != schedule_sig_hint,
                                     -n["distinct_tasks"] * n["active_penalty"], n["rule_id"]))
        prefix, suffix = "Slow schedule hint: avoid ", ". Try different tiles or warps."
        if eligible and len(prefix + eligible[0]["schedule_sig"] + suffix) > max_chars:
            prefix, suffix = "Slow: ", ""
        remaining = max_chars - len(prefix) - len(suffix)
        signatures, ids = [], []
        for node in eligible:
            sig = node["schedule_sig"]
            if remaining <= 0:
                break
            if len(sig) > remaining and signatures:
                continue
            signatures.append(sig[:remaining])
            ids.append(node["rule_id"])
            remaining -= len(sig) + 2
        if not ids:
            return "", ()
        return prefix + ", ".join(signatures) + suffix, tuple(ids)

    def snapshot(self) -> dict:
        return {"nodes": deepcopy(list(self.nodes.values()))}

    def load_snapshot(self, snapshot: dict) -> None:
        self.nodes = {node["rule_id"]: deepcopy(node) for node in snapshot["nodes"]}
