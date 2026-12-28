"""Cross-task evidence from verified failures. A screen hit is never new evidence."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace

from .types import DomainAdapter, FailureClassNode, TaskSpec


class NegativeTree:
    def __init__(self) -> None:
        self.nodes: dict[str, FailureClassNode] = {}
        self._keys: dict[tuple[str, str], str] = {}
        self._tasks: dict[str, set[int]] = {}
        self.hits: Counter[str] = Counter()
        self.donor_rule_ids: set[str] = set()

    def mark_all_as_donor(self) -> None:
        self.donor_rule_ids = set(self.nodes)

    def record_failure(self, rule: FailureClassNode, task_idx: int) -> None:
        key = (rule.failure_class, rule.signature)
        rule_id = self._keys.get(key)
        if rule_id is None:
            rule_id = rule.rule_id
            if rule_id in self.nodes:
                raise ValueError(f"Conflicting failure rule ID {rule_id}")
            self._keys[key] = rule_id
            self._tasks[rule_id] = set()
            self.nodes[rule_id] = replace(rule, first_task_idx=task_idx, count=0, reversal_count=0)

        node = self.nodes[rule_id]
        # Both phases number tasks from one. Keep recipient observations of
        # inherited rules distinct without renumbering the saved donor state.
        identity = -task_idx - 1 if rule_id in self.donor_rule_ids else task_idx
        self._tasks[rule_id].add(identity)
        node.distinct_tasks = len(self._tasks[rule_id])
        node.count += 1
        node.last_task_idx = task_idx
        # Repeated verification strengthens a rule, retaining the cost of reversals.
        confidence = min(1.0, 0.6 + 0.1 * node.count + 0.1 * node.distinct_tasks)
        node.soft_penalty = max(0.1, confidence * 0.7 ** node.reversal_count)

    def record_reversal(self, rule_id: str) -> None:
        node = self.nodes[rule_id]
        node.reversal_count += 1
        node.soft_penalty = max(0.1, node.soft_penalty * 0.7)

    def prescreen(
        self, adapter: DomainAdapter, code: str, task: TaskSpec,
    ) -> list[tuple[FailureClassNode, str]]:
        learned = [node for node in self.nodes.values() if node.count >= 1]
        return adapter.prescreen_with_t_minus(code, learned, task) if learned else []

    def should_skip(self, rule_ids: tuple[str, ...]) -> bool:
        """Recheck every fourth match and all weak matches to allow reversals."""
        return bool(rule_ids) and all(
            self.nodes[r].soft_penalty >= 0.5 and (self.hits[r] + 1) % 4
            for r in rule_ids
        )

    def format_top_pitfalls(self, task_family_hint: str, max_chars: int) -> str:
        return self.format_top_pitfalls_with_meta(task_family_hint, max_chars, 0)[0]

    def format_top_pitfalls_with_meta(
        self, task_family_hint: str, max_chars: int, current_task_idx: int,
    ) -> tuple[str, tuple[str, ...], bool, bool]:
        """Attribute only visible lines, including a clipped first line."""
        def rank(n: FailureClassNode) -> tuple:
            score = (2 * n.distinct_tasks + n.count) * n.soft_penalty
            return -score, task_family_hint not in n.signature, n.rule_id

        lines = []
        displayed = []
        remaining = max_chars
        for node in sorted(self.nodes.values(), key=rank):
            line = f"- {node.signature} — {node.fix_hint}".rstrip()
            if remaining < len(line):
                if lines or remaining <= 0:
                    break
                line = line[:remaining]
            lines.append(line)
            displayed.append(node.rule_id)
            remaining -= len(line) + 1
        prior, donor = self.advice_origins(displayed, current_task_idx)
        return "\n".join(lines), tuple(displayed), prior, donor

    def advice_origins(
        self, displayed: list[str] | tuple[str, ...], current_task_idx: int,
    ) -> tuple[bool, bool]:
        donor = not self.donor_rule_ids.isdisjoint(displayed)
        prior = donor or any(self.nodes[r].first_task_idx < current_task_idx for r in displayed)
        return prior, donor

    def snapshot(self) -> dict:
        return {
            "nodes": [asdict(n) for n in self.nodes.values()],
            "tasks": {k: sorted(v) for k, v in self._tasks.items()},
            "hits": dict(self.hits),
            "donor_rule_ids": sorted(self.donor_rule_ids),
        }

    def load_snapshot(self, snapshot: dict) -> None:
        nodes = [FailureClassNode(**row) for row in snapshot["nodes"]]
        self.nodes = {n.rule_id: n for n in nodes}
        self._keys = {(n.failure_class, n.signature): n.rule_id for n in nodes}
        self._tasks = {k: set(v) for k, v in snapshot["tasks"].items()}
        self.hits = Counter(snapshot["hits"])
        self.donor_rule_ids = set(snapshot.get("donor_rule_ids", ()))
