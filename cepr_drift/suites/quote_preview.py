"""Independent synthetic development service. Kept out of all CEPR pilot streams."""
from dataclasses import dataclass, replace
from random import Random

from cepr_drift.accounting import charge_probe_step
from cepr_drift.suites import ComponentVerifier, SuiteEpisodeBundle
from cepr_drift.suites.rule_repo import (
    _bind_private_oracle, _bind_public_verifier, _check_1b_sentinel, get_rule_repo_conservative_fallback,
)
from cepr_drift.types import ObservableContext, TokenUsage

TRACK = "1B_pricing_compliance"


def _order(fields, mask, price):
    return dict(tier="vip", region="UK", fee_unit="usd", promo_mode="none", leverage=1.,
                surcharge_raw=2., items=[dict(price=float(price), qty=1)],
                **{key: bool(mask & (1 << i)) for i, key in enumerate(fields)})


class QuotePort:
    """Only the read operations are metered. The design space is public."""
    protocol = "anonymous-quote-v1"

    def __init__(self, fields, price, read, limit, calibrate, available):
        self.fields = fields
        self.price = price
        self._read = read
        self._limit = limit
        self.can_calibrate = calibrate
        self.available = available
        self.probes_used = 0
        self.frozen = None

    def order(self, mask):
        return _order(self.fields, mask, self.price)

    @property
    def remaining(self):
        return self._limit - self.probes_used

    def lamp(self, physical):
        if not self.can_calibrate or physical not in range(3):
            raise ValueError("unavailable readback")
        return self._read("lamp", physical)

    def preview(self, physical):
        if physical not in range(8):
            raise ValueError("invalid switch")
        return self._read("preview", physical)

    def confirm(self, frozen_digest):
        if not frozen_digest:
            raise ValueError("freeze first")
        result = self._read("confirm", None)
        self.frozen = frozen_digest
        return result


@dataclass(frozen=True)
class Scenario:
    salt: int
    switch: int
    disjunction: bool = False

    def bundle(self, template, *, limit=6, calibrate=True, available=tuple(range(8))):
        rng = Random(self.salt)
        fields = tuple(f"attr_{rng.getrandbits(40):010x}" for _ in range(3))
        wiring = rng.sample(range(3), 3)
        price = rng.randrange(80, 180)
        check = rng.randrange(8)
        switch, disjunction = self.switch, self.disjunction

        def quote(mask, gross):
            alternate = bool(switch and ((mask & switch) if disjunction else (mask & switch) == switch))
            subtotal = round(gross * (1. if alternate else .85) + 2., 4)
            tax = round(subtotal * (.08 if alternate else .18), 4)
            return dict(final_total=round(subtotal + tax, 4), subtotal=subtotal, tax_amount=tax,
                        compliance_mode="standard")

        def read(kind, i):
            if port.remaining <= 0 or port.frozen is not None:
                raise ValueError("closed instrument")
            port.probes_used += 1
            charge_probe_step(TokenUsage(uncached_input=24, output=8))
            if kind == "lamp":
                return wiring[i]
            if kind == "preview":
                logical = sum(1 << field for j, field in enumerate(wiring) if i & (1 << j))
                if logical not in available:
                    raise ValueError("unavailable setting")
                return quote(logical, price)
            if kind == "confirm":
                return dict(input=_order(fields, check, price + 111), expected=quote(check, price + 111))
            raise ValueError("unknown read")

        port = QuotePort(fields, price, read, limit, calibrate, available)
        contexts = (ObservableContext.from_mappings("quote-preview", extra_keys=fields),)
        def withhold(components):
            return get_rule_repo_conservative_fallback(TRACK, components)
        view = replace(template, step_idx=template.step_idx + 1, observable_contexts=contexts,
                       public_train_cases=(), public_val_slices=(), feasible_twin_cases=(),
                       seed_components=(), twin_contexts=(), probe_interface=port, safe_fallback=withhold,
                       ignorable_context_keys=frozenset(), twin_verifier=None, val_slice_verifier=None,
                       public_verifier=ComponentVerifier(_bind_public_verifier(TRACK, ()),
                                                         next(iter(template.sentinel_components)), _check_1b_sentinel))
        cases = tuple(dict(input=_order(fields, m, price + 222), expected=quote(m, price + 222),
                           abstention_permitted=True) for m in range(8))
        return SuiteEpisodeBundle(view, "preview", "private", True, False,
                                  ComponentVerifier(_bind_private_oracle(TRACK, cases), None, None),
                                  {}, {}, cases)
