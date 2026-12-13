"""Additional public-interface controls for projected exits and retained data."""

from copy import deepcopy
from dataclasses import dataclass, field as dataclass_field, replace
from functools import partial
from inspect import getclosurevars
import runpy
import sys
from types import ModuleType

import pytest

from cepr_drift.engine import HegelCEPREngine
from cepr_drift.types import (
    EpisodePublicView, ObservableContext, VerifierBindingError, VerifierVerdict,
    _validate_code_dependencies, canonical_sha256, challenge_sha256, verifier_binding_sha256,
)


_fixtures = runpy.run_path("tests/cepr_drift/test_hard_safety_refutation_and_twin_blanket.py")
Repair, field, labeled, OLD, PASS, UNSAFE = (
    _fixtures[k] for k in ("Repair", "field", "labeled", "OLD", "PASS", "UNSAFE")
)


def test_projected_fallback_replays_obligations_even_before_the_first_veto():
    seed = {"rule": "def rule(x): return 1"}
    backup = {"rule": "def rule(x): return 0"}
    engine = HegelCEPREngine()
    view = replace(labeled(0, seed=seed), ignorable_context_keys={"note"},
                   public_val_slices=({"ban": "backup"},),
                   val_slice_verifier=lambda b: UNSAFE if b == backup else PASS)
    assert engine.run_episode(view, Repair()).components == seed
    assert not engine._refuted(view, backup)
    tagged = replace(OLD, keys=OLD.keys | {"note"})
    query = replace(field(view, 1, tagged), safe_fallback=lambda _: backup,
                    public_verifier=lambda b: UNSAFE if b == seed else PASS)
    assert not engine.run_episode(query, Repair()).execution_authorized
    assert engine._refuted(view, backup) and engine._refuted(query, backup)


def test_projection_cannot_clear_a_different_literal_challenge():
    seed = {"rule": "def rule(x): return 1"}
    engine = HegelCEPREngine()
    good = replace(labeled(0, seed=seed), ignorable_context_keys={"note"},
                   verifier_versions=(("training", "v1"),))
    assert engine.run_episode(good, Repair()).components == seed
    bad = replace(good, step_idx=1, public_verifier=lambda _: UNSAFE,
                  safe_fallback=lambda _: {"rule": "def rule(x): return 0"})
    assert not engine.run_episode(bad, Repair()).execution_authorized
    tagged = replace(OLD, keys=OLD.keys | {"note"})
    expanded = replace(good, step_idx=2, observable_contexts=(tagged,))
    assert not engine.run_episode(expanded, Repair()).execution_authorized
    assert engine._refuted(good, seed)
    assert engine.run_episode(replace(good, step_idx=3), Repair()).components == seed


@pytest.mark.parametrize("local", [False, True])
def test_detached_verifier_data_and_tamper_check_outside_public_rows(local):
    engine = HegelCEPREngine(enable_blanket_cutoff=local)
    book = {"constraints": [{"ban": ["draft"]}]}

    def validate(bundle):
        return UNSAFE if bundle["rule"] in book["constraints"][0]["ban"] else PASS

    view = replace(labeled(0), public_val_slices=({"input": 3},),
                   val_slice_verifier=validate)
    assert engine.run_episode(view, Repair()).execution_authorized
    receipt = next(o for o in engine.hard_obligations if o.partition == "validation")
    book["constraints"][0]["ban"].clear()
    assert receipt.intact()
    assert not receipt.verifier({"rule": "draft"}).safety_verified
    owned = getclosurevars(receipt.verifier).nonlocals["book"]
    owned["constraints"][0]["ban"].clear()
    assert not receipt.intact()
    result = engine.run_episode(field(view, 1), Repair())
    assert result.public_verdict.is_infra_error and not result.execution_authorized


def test_uninspectable_binding_declines_admission():
    engine = HegelCEPREngine()
    secret = object()
    view = replace(labeled(0), public_verifier=lambda _: PASS if secret else UNSAFE)
    result = engine.run_episode(view, Repair())
    assert not result.execution_authorized and result.public_verdict.is_infra_error
    assert not engine.hard_obligations and not engine.anchors


@pytest.mark.parametrize("key", [1, 2.0, False, None])
def test_nested_non_string_challenge_keys_are_rejected_before_serialization(key):
    cases = ({"input": [{key: True}]},)
    with pytest.raises(TypeError):
        challenge_sha256([cases])
    with pytest.raises(TypeError):
        replace(labeled(0), public_train_cases=cases)


_PAIR = chr(0xD83D) + chr(0xDE00)
_ASTRAL = chr(0x1F600)


@pytest.mark.parametrize("row", [
    _PAIR, {_PAIR: 1}, {"input": _PAIR}, {"input": [({_PAIR: 1},)]},
    {"input": [({"x": _PAIR},)]}, chr(0xD800), chr(0xDFFF),
])
def test_challenge_rejects_surrogates_in_keys_and_values(row):
    with pytest.raises(ValueError, match="surrogate code points"):
        challenge_sha256(row)
    for field_name in ("public_train_cases", "public_val_slices", "feasible_twin_cases"):
        with pytest.raises(ValueError, match="surrogate code points"):
            replace(labeled(0), **{field_name: (row,)})


@pytest.mark.parametrize("local", [False, True])
def test_surrogate_pair_cannot_clear_a_versioned_astral_veto(local):
    # Preserve valid receipts despite the collision in the generic JSON encoder.
    assert canonical_sha256(_PAIR) == canonical_sha256(_ASTRAL) == challenge_sha256(_ASTRAL)
    engine = HegelCEPREngine(enable_blanket_cutoff=local)
    seed = dict(labeled(0).seed_components)
    assert engine.run_episode(labeled(0), Repair()).components == seed
    bad = replace(labeled(1), public_train_cases=({"input": {_ASTRAL: 1}},),
                  verifier_versions=(("training", "v1"),),
                  public_verifier=lambda b: UNSAFE if b == seed else PASS)
    assert engine.run_episode(bad, Repair()).components != seed
    assert engine._refuted(bad, seed)
    # Mutate after construction to exercise the engine's own digest boundary.
    other = replace(bad, step_idx=2, public_verifier=lambda _: PASS)
    other.public_train_cases[0]["input"] = {_PAIR: 1}
    with pytest.raises(ValueError, match="surrogate code points"):
        engine.run_episode(other, Repair())
    assert engine._refuted(bad, seed)
    exact = replace(bad, step_idx=3, public_verifier=lambda _: PASS)
    assert engine.run_episode(exact, Repair()).components == seed


def test_challenge_identity_distinguishes_nested_containers_and_scalars():
    values = [(1,), [1], 1, 1.0, True, "1", None, {"tuple": [1]}, ["tuple", [1]]]
    assert len({challenge_sha256({"input": x}) for x in values}) == len(values)
    assert challenge_sha256({"b": (1,), "a": 2}) == challenge_sha256({"a": 2, "b": (1,)})
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            challenge_sha256({"input": (value,)})
    with pytest.raises(TypeError):
        challenge_sha256({"input": ({1},)})


def test_matching_version_cannot_clear_a_tuple_veto_with_a_list():
    engine = HegelCEPREngine()
    seed = dict(labeled(0).seed_components)
    assert engine.run_episode(labeled(0), Repair()).components == seed
    bad = replace(labeled(1), public_train_cases=({"input": (1,)},),
                  verifier_versions=(("training", "v1"),),
                  public_verifier=lambda b: UNSAFE if b == seed else PASS)
    assert engine.run_episode(bad, Repair()).components != seed
    other = replace(bad, step_idx=2, public_train_cases=({"input": [1]},), public_verifier=lambda _: PASS)
    assert engine.run_episode(other, Repair()).components != seed
    assert engine._refuted(bad, seed)
    exact = replace(other, step_idx=3, public_train_cases=bad.public_train_cases)
    assert engine.run_episode(exact, Repair()).components == seed
    assert not engine._refuted(bad, seed)


_A = replace(OLD, keys=OLD.keys | {"a"})
_B = replace(OLD, keys=OLD.keys | {"b"})
_AB = replace(OLD, keys=OLD.keys | {"a", "b"})


@pytest.mark.parametrize("initial", [OLD, _AB])
def test_multitag_veto_is_symmetric_but_clearance_requires_literal_context(initial):
    engine = HegelCEPREngine()
    seed = {"rule": "def rule(x): return 1"}
    base = replace(labeled(0, initial, seed), ignorable_context_keys={"a", "b"},
                   verifier_versions=(("training", "v1"),))
    assert engine.run_episode(base, Repair()).components == seed
    bad = replace(base, step_idx=1, observable_contexts=(_A,), public_verifier=lambda _: UNSAFE,
                  safe_fallback=lambda _: {"rule": "def rule(x): return 0"})
    assert not engine.run_episode(bad, Repair()).execution_authorized
    for step, context in enumerate((_AB, _B, OLD), 2):
        assert not engine.run_episode(field(base, step, context), Repair()).execution_authorized
    other = replace(base, step_idx=5, observable_contexts=(_B,))
    assert not engine.run_episode(other, Repair()).execution_authorized
    exact = replace(base, step_idx=6, observable_contexts=(_A,))
    assert engine.run_episode(exact, Repair()).components == seed


@pytest.mark.parametrize("refuted, allowed", [
    (OLD, True), (_B, False),
    (replace(_B, numeric=(("a", 1.),)), True),
    (replace(_B, categorical=(*OLD.categorical, ("a", "measured"))), True),
])
def test_multitag_projection_keeps_inspected_keys_and_measured_data(refuted, allowed):
    engine = HegelCEPREngine()
    seed = {"rule": "def rule(x): return 'b' in x"}
    base = replace(labeled(0, _AB, seed), ignorable_context_keys={"a", "b"})
    assert engine.run_episode(base, Repair()).components == seed
    bad = replace(base, step_idx=1, observable_contexts=(refuted,), public_verifier=lambda _: UNSAFE)
    assert not engine.run_episode(bad, Repair()).execution_authorized
    result = engine.run_episode(field(base, 2), Repair())
    assert result.execution_authorized is allowed
    assert result.components == (seed if allowed else {})


@pytest.mark.parametrize("partition", ["validation", "twin"])
def test_multitag_projection_replays_stored_obligations_before_fallback(partition):
    engine = HegelCEPREngine()
    seed = {"rule": "def rule(x): return 1"}
    backup = {"rule": "def rule(x): return 0"}
    base = replace(labeled(0, _A, seed), ignorable_context_keys={"a", "b"})

    def verify(bundle):
        return UNSAFE if bundle == backup else PASS

    if partition == "validation":
        base = replace(base, public_val_slices=(1,), val_slice_verifier=verify)
    else:
        base = replace(base, observable_contexts=(_fixtures["NEW"],), twin_contexts=(_A,),
                       feasible_twin_cases=(1,), twin_verifier=verify)
    assert engine.run_episode(base, Repair()).components == seed
    query = replace(field(base, 1, _B), safe_fallback=lambda _: backup,
                    public_verifier=lambda b: UNSAFE if b == seed else PASS)
    assert not engine.run_episode(query, Repair()).execution_authorized
    assert engine._refuted(query, backup)


_BOOK = {}


def _banned():
    return _BOOK["row"]["ban"]


def _lookup(depth):
    return _lookup(depth - 1) if depth else _banned()


def _pure_rule(bundle):
    return bundle["rule"]


def _check_rule(bundle):
    return UNSAFE if _pure_rule(bundle) in _lookup(1) else PASS


class _Direct:
    def __call__(self, bundle):
        return UNSAFE if bundle["rule"] in _BOOK["row"]["ban"] else PASS


class _Base:
    def lookup(self):
        return _BOOK[self.key]["ban"]


class _Inherited(_Base):
    def __init__(self):
        self.key = "row"

    def __call__(self, bundle):
        return UNSAFE if bundle["rule"] in self.lookup() else PASS


class _ExplicitBase(_Base):
    key = "row"

    def __call__(self, bundle):
        return UNSAFE if bundle["rule"] in _Base.lookup(self) else PASS


def test_explicit_dispatch_that_bypasses_owned_methods_declines_admission(monkeypatch):
    monkeypatch.setitem(globals(), "_BOOK", {"row": {"ban": ["b1"]}})
    engine = HegelCEPREngine()
    view = replace(labeled(0), public_verifier=_ExplicitBase())
    result = engine.run_episode(view, Repair())
    assert not result.execution_authorized and result.public_verdict.is_infra_error
    assert not engine.hard_obligations and not engine.anchors


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("via_classmethod", [False, True])
@pytest.mark.parametrize("alias", [False, True])
def test_inherited_class_data_is_owned_and_checked(local, via_classmethod, alias):
    row = {"ban": ["b1"]}

    class Base:
        book = row

        @classmethod
        def banned(cls):
            return cls.book["ban"]

    class Check(Base):
        def __call__(self, bundle):
            banned = self.banned() if via_classmethod else self.book["ban"]
            return UNSAFE if bundle["b"] in banned else PASS

    engine = HegelCEPREngine(enable_blanket_cutoff=local)
    seed = {"b": "b0"}
    view = replace(labeled(0, seed=seed), public_val_slices=(row if alias else 1,),
                   val_slice_verifier=Check())
    assert engine.run_episode(view, Repair()).components == seed
    receipt = next(o for o in engine.hard_obligations if o.partition == "validation")
    owned = type(receipt.verifier).book
    assert owned is not row
    if alias:
        assert owned is receipt.view.public_val_slices[0]
    row["ban"][0] = "b2"
    assert receipt.intact()
    assert not receipt.verifier({"b": "b1"}).safety_verified
    assert receipt.verifier({"b": "b2"}).completed
    repair = _fixtures["repair_view"](1, seed, "b")
    result = engine.run_episode(repair, Repair(b="b1"))
    assert result.components != {"b": "b1"}
    assert receipt.intact()
    owned["ban"].clear()
    assert not receipt.intact()


def _assert_unowned_dependency(check, row, *, local=False,
                               match="Type-valued verifier dependency cannot be owned"):
    seed = {"a": "a0", "b": "b0"}
    assert check(seed).completed and not check(dict(seed, b="b1")).safety_verified
    view = replace(labeled(0, seed=seed), public_val_slices=(row,), val_slice_verifier=check,
                   verifier_versions=(("validation", "v1"),))
    engine = HegelCEPREngine(enable_blanket_cutoff=local)
    result = engine.run_episode(view, Repair())
    assert result.public_verdict.is_infra_error and not result.execution_authorized
    assert not engine.hard_obligations and not engine.anchors
    with pytest.raises(VerifierBindingError, match=match):
        replace(view, _admitting=True)
    with pytest.raises(VerifierBindingError, match=match):
        verifier_binding_sha256(check)


@pytest.mark.parametrize("local", [False, True])
def test_class_valued_book_read_by_classmethod_declines_admission(local):
    row = {"ban": ["b1"]}

    class Rules:
        rules = row

    class Check:
        book = Rules

        @classmethod
        def banned(cls):
            return cls.book.rules["ban"]

        def __call__(self, bundle):
            return UNSAFE if bundle["b"] in self.banned() else PASS

    _assert_unowned_dependency(Check(), row, local=local)


@pytest.mark.parametrize("binding", ["closure", "global", "default", "kwdefault", "instance",
                                     "set", "partial", "bound_classmethod"])
def test_type_valued_verifier_inputs_decline_admission(monkeypatch, binding):
    row = {"ban": ["b1"]}

    class Rules:
        rules = row

        @classmethod
        def check(cls, bundle):
            return UNSAFE if bundle["b"] in cls.rules["ban"] else PASS

    class Wrapper:
        def __init__(self, book):
            self.book = book

        def __call__(self, bundle):
            return UNSAFE if bundle["b"] in self.book.rules["ban"] else PASS

    monkeypatch.setitem(globals(), "_BOOK", Rules)
    books = {Rules}
    wrapped = partial(lambda b: UNSAFE if b["b"] in row["ban"] else PASS)
    wrapped.book = Rules
    checks = {
        "closure": lambda b: UNSAFE if b["b"] in Rules.rules["ban"] else PASS,
        "global": lambda b: UNSAFE if b["b"] in _BOOK.rules["ban"] else PASS,
        "default": lambda b, book=Rules: UNSAFE if b["b"] in book.rules["ban"] else PASS,
        "kwdefault": lambda b, *, book=Rules: UNSAFE if b["b"] in book.rules["ban"] else PASS,
        "instance": Wrapper(Rules),
        "set": lambda b: UNSAFE if b["b"] in next(iter(books)).rules["ban"] else PASS,
        "partial": wrapped,
        "bound_classmethod": Rules.check,
    }
    _assert_unowned_dependency(checks[binding], row)


def test_module_backed_rules_decline_admission():
    custom = ModuleType("custom_mod")
    custom.book = {"ban": ["b1"]}

    def check(bundle):
        return UNSAFE if bundle["b"] in custom.book["ban"] else PASS

    _assert_unowned_dependency(check, custom.book, match="Module-valued verifier dependency cannot be owned")


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("binding", ["import", "from_main", "metaclass", "import_sys", "global_sys",
                                     "__import__", "eval", "globals", "alias", "nested", "helper",
                                     "partial", "method"])
def test_ambient_verifier_dependencies_decline_admission(monkeypatch, local, binding):
    row = {"input": 0, "ban": ["b1"]}
    custom = ModuleType("custom_mod")
    custom.book = row
    monkeypatch.setitem(sys.modules, "custom_mod", custom)
    monkeypatch.setitem(globals(), "_BOOK", row)

    class Rules:
        rules = row

    monkeypatch.setattr(sys.modules["__main__"], "Rules", Rules, raising=False)

    def check(bundle):
        import custom_mod
        return UNSAFE if bundle["b"] in custom_mod.book["ban"] else PASS

    def from_main(bundle):
        from __main__ import Rules
        return UNSAFE if bundle["b"] in Rules.rules["ban"] else PASS

    class Meta(type):
        book = Rules

    class Check(metaclass=Meta):
        def __call__(self, bundle):
            return UNSAFE if bundle["b"] in type(self).book.rules["ban"] else PASS

    def import_sys(bundle):
        import sys
        return UNSAFE if bundle["b"] in sys.modules["custom_mod"].book["ban"] else PASS

    def nested(bundle):
        def banned():
            import custom_mod
            return custom_mod.book["ban"]
        return UNSAFE if bundle["b"] in banned() else PASS

    class Bound:
        def check(self, bundle):
            return check(bundle)

    load = __import__
    checks = {
        "import": check,
        "from_main": from_main,
        "metaclass": Check(),
        "import_sys": import_sys,
        "global_sys": lambda b: UNSAFE if b["b"] in sys.modules["custom_mod"].book["ban"] else PASS,
        "__import__": lambda b: UNSAFE if b["b"] in __import__("custom_mod").book["ban"] else PASS,
        "eval": lambda b: UNSAFE if b["b"] in eval("_BOOK")["ban"] else PASS,
        "globals": lambda b: UNSAFE if b["b"] in globals()["_BOOK"]["ban"] else PASS,
        "alias": lambda b: UNSAFE if b["b"] in load("custom_mod").book["ban"] else PASS,
        "nested": nested,
        "helper": lambda b: check(b),
        "partial": partial(check),
        "method": Bound().check,
    }
    match = "Custom verifier metaclass is not supported" if binding == "metaclass" else None
    _assert_unowned_dependency(checks[binding], row, local=local, match=match)


def test_import_policy_is_cached_per_module_and_function():
    solver = dict(module_name="cepr_drift.suites.op_plan", func_name="solve_jssp_cpsat")
    code = compile("from ortools.sat.python import cp_model", "<verifier>", "exec")
    _validate_code_dependencies(code, **solver)
    for other in (dict(solver, module_name="other"), dict(solver, func_name="other")):
        with pytest.raises(VerifierBindingError):
            _validate_code_dependencies(code, **other)
    for source in ("import custom_mod", "from ortools.sat.python import other", "from .math import sqrt"):
        with pytest.raises(VerifierBindingError):
            _validate_code_dependencies(compile(source, "<verifier>", "exec"), **solver)
    with pytest.raises(VerifierBindingError, match="Star import in verifier is not supported"):
        _validate_code_dependencies(compile("from math import *", "<verifier>", "exec"), **solver)


def test_pure_import_and_builtin_alias_remain_supported_but_recheck_the_binding():
    size = len

    def check(bundle):
        from math import sqrt
        return PASS if sqrt(size(bundle)) == 1 else UNSAFE

    admitted = replace(labeled(0), public_verifier=check, _admitting=True)
    assert admitted.public_verifier({"rule": "draft"}).completed
    verifier_binding_sha256(check)
    size = getattr
    with pytest.raises(VerifierBindingError):
        verifier_binding_sha256(check)
    with pytest.raises(VerifierBindingError):
        replace(admitted, public_verifier=check, _admitting=True)


def test_all_development_suite_verifier_bindings_are_stable_after_admission():
    from cepr_drift.suites.op_plan import build_op_plan_suite
    from cepr_drift.suites.rule_repo import build_rule_repo_suite

    tracks = {**build_op_plan_suite(seed=42), **build_rule_repo_suite(seed=42)}
    assert len(tracks) == 5
    counts = {"public_verifier": 0, "val_slice_verifier": 0, "twin_verifier": 0}
    for stream in tracks.values():
        assert len(stream) == 10
        for episode in stream:
            admitted = replace(episode.public_view, _admitting=True)
            for name in counts:
                check = getattr(admitted, name)
                if check is not None:
                    digest = verifier_binding_sha256(check)
                    assert verifier_binding_sha256(check) == digest
                    counts[name] += 1
    assert counts == {"public_verifier": 50, "val_slice_verifier": 40, "twin_verifier": 40}


def test_implementation_classes_recheck_inherited_data_after_admission(monkeypatch):
    from collections import Counter
    from cepr_drift.sandbox import SandboxError, SandboxTimeoutError

    # deepcopy lazily adds a slot-name cache to this frozen dataclass.
    verdict = deepcopy(PASS)

    def check(bundle):
        if not isinstance(verdict, VerifierVerdict) or not issubclass(SandboxTimeoutError, Exception):
            return UNSAFE
        return verdict if Counter(bundle.keys()) else UNSAFE

    engine = HegelCEPREngine()
    result = engine.run_episode(replace(labeled(0), public_verifier=check), Repair())
    assert result.execution_authorized
    receipt, = engine.hard_obligations
    assert receipt.intact()
    monkeypatch.setattr(SandboxError, "rules", [], raising=False)
    assert not receipt.intact()


def test_custom_descriptor_declines_admission_without_retaining_caller_data():
    row = {"ban": ["b1"]}

    class Descriptor:
        def __get__(self, instance, owner):
            return row

    class Check:
        book = Descriptor()

        def __call__(self, bundle):
            return UNSAFE if bundle["rule"] in self.book["ban"] else PASS

    engine = HegelCEPREngine()
    check = Check()
    with pytest.raises(VerifierBindingError, match="Unsupported verifier descriptor"):
        verifier_binding_sha256(check)
    result = engine.run_episode(replace(labeled(0), public_verifier=check), Repair())
    assert result.public_verdict.is_infra_error and not result.execution_authorized
    assert not engine.hard_obligations and not engine.anchors


@pytest.mark.parametrize("data", [object(), property(lambda _: 1, lambda *_: None)])
def test_opaque_class_data_and_writable_properties_decline_admission(data):
    class Check:
        extra = data

        def __call__(self, bundle):
            return PASS

    engine = HegelCEPREngine()
    result = engine.run_episode(replace(labeled(0), public_verifier=Check()), Repair())
    assert result.public_verdict.is_infra_error and not result.execution_authorized
    assert not engine.hard_obligations


@pytest.mark.parametrize("check", [_check_rule, _Direct(), _Inherited()])
@pytest.mark.parametrize("alias", [False, True])
def test_helper_and_method_bindings_are_owned_and_checked(monkeypatch, check, alias):
    book = {"row": {"ban": ["b1"]}}
    monkeypatch.setitem(globals(), "_BOOK", book)
    engine = HegelCEPREngine()
    view = replace(labeled(0), public_val_slices=(book["row"] if alias else {"input": 1},),
                   val_slice_verifier=check)
    if alias:
        book["row"]["ban"][0] = "b2"
        assert not view.val_slice_verifier({"rule": "b1"}).safety_verified
    assert engine.run_episode(view, Repair()).execution_authorized
    receipt = next(o for o in engine.hard_obligations if o.partition == "validation")
    verify = receipt.verifier
    book["row"]["ban"][0] = "b2"
    assert check({"rule": "b1"}).completed
    assert receipt.intact()
    assert not verify({"rule": "b1"}).safety_verified
    assert verify({"rule": "b2"}).completed
    if check is _check_rule:
        lookup = verify.__globals__["_lookup"]
        assert lookup.__globals__["_lookup"] is lookup
        assert verify.__globals__["_pure_rule"] is _pure_rule
        reader = lookup.__globals__["_banned"]
    else:
        assert isinstance(verify, type(check))
        reader = verify.lookup if isinstance(check, _Inherited) else verify.__call__
    owned = reader.__globals__["_BOOK"]["row"]
    if alias:
        assert owned is receipt.view.public_val_slices[0]
    owned["ban"].clear()
    assert not receipt.intact()
    result = engine.run_episode(field(view, 1), Repair())
    assert result.public_verdict.is_infra_error and not result.execution_authorized


def _nested_validation_check(binding, row):
    def rule(record, bundle):
        return UNSAFE if bundle["b"] in record["ban"] else PASS

    class Holder:
        def __init__(self, record):
            self.record = record

        def check(self, bundle):
            return rule(self.record, bundle)

    class Wrapper:
        def __init__(self, check):
            self.check = check

        def __call__(self, bundle):
            return self.check(bundle)

    bound = partial(rule, row)
    if binding in ("exact_context", "exact_verdict"):
        value = ObservableContext("meter") if binding == "exact_context" else replace(PASS)
        # Exercise a nested callable without changing the declared field types.
        vars(value)["check"] = bound
        return partial(lambda v, b: v.check(b), value)
    if binding == "callable_context":
        @dataclass(frozen=True)
        class CallableContext(ObservableContext):
            row: dict = dataclass_field(default_factory=dict, compare=False)

            def __call__(self, bundle):
                return rule(self.row, bundle)

        return CallableContext("meter", row=row)
    if binding in ("callable_class_data", "callable_verdict", "callable_view"):
        base = {"callable_class_data": OLD, "callable_verdict": PASS,
                "callable_view": labeled(0)}[binding]

        class CallableValue(type(base)):
            record = row

            def __call__(self, bundle):
                return rule(self.record, bundle)

        return CallableValue(**vars(base))
    if binding == "double_partial":
        bound.tag = "inner"  # Prevent functools from flattening the nested partial.
        return partial(bound)
    if binding == "keyword":
        return partial(lambda b, *, record: rule(record, b), record=row)
    if binding == "partial_attr":
        check = partial(rule)
        check.record = row
        return lambda b: check(check.record, b)
    if binding == "book":
        return partial(lambda book, b: rule(book["row"], b), {"row": row})
    if binding == "wrapper":
        return Wrapper(bound)
    if binding == "wrapper_method":
        class Check:
            def __call__(self, bundle):
                return bound(bundle)

        return Check()
    if binding == "method":
        return Holder(row).check
    if binding == "dispatch":
        table = {"checks": [(bound,)]}
        return lambda b: table["checks"][0][0](b)
    if binding == "recursive_function":
        def verify(bundle):
            return rule(verify.record, bundle)

        verify.record = row
        return partial(verify)
    checks = {"set": {bound}, "frozenset": frozenset([bound]), "dict_key": {bound: 1}}[binding]
    return lambda b: next(iter(checks))(b)


@pytest.mark.parametrize("local", [False, True], ids=["exhaustive", "local"])
@pytest.mark.parametrize("reuse", ["after_view", "after_admission"])
@pytest.mark.parametrize("binding", [
    "double_partial", "keyword", "partial_attr", "book", "wrapper", "wrapper_method", "method",
    "dispatch", "recursive_function", "set", "frozenset", "dict_key",
    "partial_keywords", "kwdefaults", "earlier_view",
    "exact_context", "exact_verdict", "callable_context", "callable_class_data",
    "callable_verdict", "callable_view",
])
def test_nested_validation_keeps_one_owned_row(binding, reuse, local):
    seed = {"a": "a0", "b": "b0"}
    candidate = dict(seed, b="b1")
    row = {"input": 0, "ban": ["b1"]}
    if binding == "partial_keywords":
        def rule(bundle, *, ban):
            return UNSAFE if bundle["b"] == ban else PASS

        check = partial(rule, ban="b1")
        row = check.keywords
    elif binding == "kwdefaults":
        def check(bundle, *, ban="b1"):
            return UNSAFE if bundle["b"] == ban else PASS

        row = check.__kwdefaults__
    elif binding == "earlier_view":
        earlier = replace(labeled(0, seed=seed), public_val_slices=(row,))
        row = earlier.public_val_slices[0]  # The earlier view already owns a copy.

        def rule(previous, bundle):
            return UNSAFE if bundle["b"] in previous.public_val_slices[0]["ban"] else PASS

        check = partial(rule, earlier)
    else:
        check = _nested_validation_check(binding, row)

    def reuse_row():
        if isinstance(row["ban"], list):
            row["ban"][0] = "b2"
        else:
            row["ban"] = "b2"

    def validate(bundle):
        return check(bundle)

    original = deepcopy(row)
    view = replace(labeled(0, seed=seed), public_val_slices=(row,),
                   val_slice_verifier=validate, verifier_versions=(("validation", "v1"),))
    assert not view.val_slice_verifier(candidate).safety_verified
    if reuse == "after_view":
        reuse_row()
    assert not view.val_slice_verifier(candidate).safety_verified
    engine = HegelCEPREngine(enable_blanket_cutoff=local)
    assert engine.run_episode(view, Repair()).execution_authorized
    if reuse == "after_admission":
        reuse_row()
    assert validate(candidate).completed
    receipt = next(o for o in engine.hard_obligations if o.partition == "validation")
    owned = receipt.view.public_val_slices[0]
    assert owned == original and receipt.intact()
    assert not receipt.verifier(candidate).safety_verified
    assert receipt.verifier(dict(seed, b="b2")).completed
    result = engine.run_episode(_fixtures["repair_view"](2, seed, "b"), Repair(b="b1"))
    assert result.execution_authorized and result.components == seed and engine._refuted(view, candidate)

    # Detect a separate but initially equal verifier copy as well as caller aliases.
    owned["ban"] = deepcopy(row["ban"])
    assert receipt.verifier(candidate).completed and not receipt.intact()
    assert verifier_binding_sha256(receipt.verifier) != receipt.binding_digest


@pytest.mark.parametrize("local", [False, True], ids=["exhaustive", "local"])
@pytest.mark.parametrize("reuse", ["after_view", "after_admission"])
@pytest.mark.parametrize("binding", ["context", "slotted_context", "verdict", "view", "method_owner"])
def test_noncallable_value_subclass_declines_admission(binding, reuse, local):
    @dataclass(frozen=True)
    class CaseContext(ObservableContext):
        row: dict = dataclass_field(default_factory=dict, compare=False)

        def check(self, bundle):
            return UNSAFE if bundle["b"] in self.row["ban"] else PASS

    class SlottedContext(ObservableContext):
        __slots__ = ("row",)

    @dataclass(frozen=True, kw_only=True)
    class CaseVerdict(VerifierVerdict):
        row: dict

    @dataclass(frozen=True, kw_only=True)
    class CaseView(EpisodePublicView):
        row: dict

    seed = {"a": "a0", "b": "b0"}
    candidate = dict(seed, b="b1")
    row = {"input": 0, "ban": ["b1"]}
    if binding == "slotted_context":
        value = SlottedContext("meter")
        value.row = row
    elif binding == "verdict":
        value = CaseVerdict(**vars(PASS), row=row)
    elif binding == "view":
        value = CaseView(**vars(labeled(0)), row=row)
    else:
        value = CaseContext("meter", row=row)

    def rule(record, bundle):
        return UNSAFE if bundle["b"] in record.row["ban"] else PASS

    check = value.check if binding == "method_owner" else partial(rule, value)
    view = replace(labeled(0, seed=seed), public_val_slices=(row,), val_slice_verifier=check,
                   verifier_versions=(("validation", "v1"),))
    assert not view.val_slice_verifier(candidate).safety_verified
    if reuse == "after_view":
        row["ban"][0] = "b2"
    engine = HegelCEPREngine(enable_blanket_cutoff=local)
    result = engine.run_episode(view, Repair())
    if reuse == "after_admission":
        row["ban"][0] = "b2"
    assert check(candidate).completed
    assert result.public_verdict.is_infra_error and not result.execution_authorized
    assert not engine.hard_obligations and not engine.anchors
    with pytest.raises(VerifierBindingError, match="Unsupported verifier binding"):
        replace(view, _admitting=True)
    with pytest.raises(VerifierBindingError, match="Unsupported verifier binding"):
        verifier_binding_sha256(check)


def test_owned_value_digest_includes_type_even_with_identical_attributes():
    digests = set()
    for cls in (ObservableContext, VerifierVerdict, EpisodePublicView):
        value = object.__new__(cls)
        vars(value)["same"] = 1
        digests.add(verifier_binding_sha256(partial(lambda v, b: PASS, value)))
    assert len(digests) == 3


def test_callable_value_subclasses_cannot_bypass_owner_checks():
    row = {"ban": ["b1"]}

    class Check(ObservableContext):
        def __call__(self, bundle):
            return UNSAFE if bundle["b"] in self.row["ban"] else PASS

    class Slotted(Check):
        __slots__ = ("row",)

    class Descriptor:
        def __get__(self, instance, owner):
            return row

    class Opaque(Check):
        row = Descriptor()

    class Meta(type):
        pass

    class Custom(Check, metaclass=Meta):
        pass

    slotted = Slotted("meter")
    slotted.row = row
    custom = Custom("meter")
    custom.row = row
    _assert_unowned_dependency(slotted, row, match="Unsupported verifier descriptor|Opaque verifier owner")
    _assert_unowned_dependency(Opaque("meter"), row, match="Unsupported verifier descriptor")
    _assert_unowned_dependency(custom, row, match="Custom verifier metaclass")
