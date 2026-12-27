"""Retrieve relevant human principles and adapt their soft weights."""

from __future__ import annotations

from dataclasses import replace
from math import log, sqrt

from .types import PrincipleCard


class PriorBridge:
    def __init__(self, principles: list[PrincipleCard]) -> None:
        # An adapter may reuse its catalog across arms. Each posterior is private.
        self.cards = {card.principle_id: replace(card) for card in principles}

    def retrieve(self, gap_class: str, k: int = 2) -> list[PrincipleCard]:
        matches = [c for c in self.cards.values() if gap_class in c.trigger_classes]
        if not matches:
            matches = [c for c in self.cards.values() if "general" in c.trigger_classes]
        total_uses = sum(c.uses for c in self.cards.values())

        def rank(card: PrincipleCard) -> tuple[float, str]:
            posterior = card.alpha / (card.alpha + card.beta)
            bonus = 0.15 * sqrt(log(total_uses + 2) / (card.uses + 1))
            return -(posterior + bonus), card.principle_id

        return sorted(matches, key=rank)[:max(k, 0)]

    def update(self, principle_ids: list[str], reward: float) -> None:
        """Update each supplied card once with fractional Beta evidence.

        Even at 100% adoption (other == []), no principle is ever marked
        FALSIFIED, withdrawn or banned. Every card stays eligible for retrieval.
        """
        if not 0.0 <= reward <= 1.0:
            raise ValueError("reward must be in [0, 1]")
        cards = [self.cards[key] for key in dict.fromkeys(principle_ids)]
        for card in cards:
            card.alpha += reward
            card.beta += 1.0 - reward
            card.uses += 1
            card.successes += int(reward >= 0.5)
            card.last_gain = reward

    @staticmethod
    def build_aufhebung_directive(stall_state: dict, gap_class: str, active_guards: list[str]) -> str:
        if stall_state.get("dead_loop_detected"):
            cause = "repeated failure"
        elif stall_state.get("perf_stall_detected"):
            cause = "performance stall"
        else:
            return ""
        directive = (
            f"Aufhebung ({cause}, {gap_class}). Replace the stalled local structure "
            "with a clean redesign guided by the supplied K_human principles."
        )
        if active_guards:
            directive += " Inherit verified T- guards " + " | ".join(active_guards)
        return directive
