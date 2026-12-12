"""Synthetic visible-input controls for a single local repair, with no Lean or model."""

import pytest

from ha_hegel_b2.local_retry import propose


HEADER = "import Mathlib\n\nopen Filter Set TopologicalSpace\nopen scoped Topology\n"
COUNT = {
    "header": HEADER,
    "formal_statement": (
        "theorem example_count\n"
        "  {X : Type*} [MetricSpace X] [ConnectedSpace X] (hX : ∃ x y : X, x ≠ y) :\n"
        "  ¬ Countable (univ : Set X):= sorry"
    ),
}
EXT = {
    "header": HEADER,
    "formal_statement": (
        "theorem example_ext {X : Type*} (A I : Set (Set X)) :\n"
        "    generateFrom A = generateFrom I := sorry"
    ),
}
RW = {
    "header": "import Mathlib\nopen Complex",
    "formal_statement": "theorem example_rw (a : ℂ) : ‖a‖ ^ 2 = a.re ^ 2 + a.im ^ 2 := sorry",
}
CATALOGUE = ["Complex.normSq_eq_norm_sq"]
MISSING = "unknown constant 'Complex.sq_norm'"
FIELD = (
    "invalid field notation, function 'Countable.image' does not have argument with type "
    "(Countable ...) that can be used, it must be explicit or implicit with a unique name"
)
UNUSED = "`ext` did not consume the patterns: [s]"
UNKNOWN = "unknown identifier 's'"
EXT_BODY = "classical\next s : 1\nchange GenerateOpen A s ↔ GenerateOpen I s\nconstructor"
RW_BODY = "have hs := h\n  rw [Complex.sq_norm, Complex.sq_norm] at hs\nexact hs"
IMAGE_BODY = "rintro h\nhave hcount : s.Countable := h.image (fun z : X => dist x z)\nexact hcount"


def diagnostic(row, index, message, *, col=2, severity="error"):
    # Mirrors the generated file layout, without accessing verifier metadata.
    prefix = row["header"] + "\n\n" + row["formal_statement"].removesuffix("sorry") + "by\n"
    number = prefix.count("\n") + 1 + index
    return f"<proof>:{number}:{col}: {severity}: {message}\n"


def ext_output(warning=1, error=2, name="s"):
    return (
        diagnostic(EXT, warning, UNUSED, col=6, severity="warning")
        + "note: this linter can be disabled with `set_option linter.unusedRCasesPattern false`\n"
        + diagnostic(EXT, error, f"unknown identifier '{name}'", col=24)
    )


def edits(row, body, output):
    _, direct, receiver = propose(dict(row), body, output, list(CATALOGUE))
    return direct, receiver


def test_ext_consumes_the_matching_warning_and_only_changes_the_ext_step():
    output = ext_output() + diagnostic(EXT, 2, UNKNOWN, col=43)
    result = EXT_BODY.replace("ext s : 1", "ext s")
    assert edits(EXT, EXT_BODY, output) == (result, result)


@pytest.mark.parametrize("body,raw", [
    (EXT_BODY, diagnostic(EXT, 2, UNKNOWN)),  # Local unknown alone is not a missing API.
    (EXT_BODY, ext_output(name="t")),
    (EXT_BODY, ext_output(warning=0, error=1)),
    (EXT_BODY, ext_output(error=3)),
    (EXT_BODY, ext_output().replace("[s]", "[t]")),
    (EXT_BODY.replace("A s ↔ GenerateOpen I s", "A t ↔ GenerateOpen I t"), ext_output()),
    (EXT_BODY.replace("ext s : 1", "ext t : 1"), ext_output()),
    (EXT_BODY.replace("ext s : 1", "ext s : 2"), ext_output()),
    (EXT_BODY.replace("ext s : 1", "  ext s : 1"), ext_output()),
    (EXT_BODY.replace("ext s : 1", "-- ext s : 1"), ext_output()),
    (EXT_BODY.replace("classical", "/-").replace("constructor", "-/"), ext_output()),
])
def test_ext_abstains_on_wrong_binding_depth_position_or_comments(body, raw):
    assert propose(EXT, body, raw, CATALOGUE) is None


@pytest.mark.parametrize("line,repaired", [
    ("  rw [Complex.sq_norm, Complex.sq_norm] at hs",
     "  rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq] at hs"),
    ("  rw [Complex.sq_norm, Complex.normSq_apply] <;> ring",
     "  rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply] <;> ring"),
])
def test_rw_reverses_only_the_diagnosed_list_and_preserves_following_tactics(line, repaired):
    body = "\n".join(["have hs := h", line, "rw [Complex.sq_norm] at ha"])
    expected = "\n".join(["have hs := h", repaired, "rw [Complex.sq_norm] at ha"])
    raw = diagnostic(RW, 1, MISSING, col=8) + diagnostic(RW, 1, "tactic 'rewrite' failed")
    assert edits(RW, body, raw) == (expected, expected)


@pytest.mark.parametrize("line", [
    "  simp [Complex.sq_norm]",
    "  rw [Other.Complex.sq_norm]",
    "  rw [Complex.sq_norm_extra]",
    "  rw [Complex.sq_norm']",
    "  rw [Complex.normSq_apply] -- Complex.sq_norm",
    "  rw [/- Complex.sq_norm -/ Complex.normSq_apply]",
    "  rw [Complex.sq_norm",
    "  rw [← Complex.sq_norm]",
    "  -- rw [Complex.sq_norm]",
])
def test_rw_requires_an_entire_uncommented_name_inside_rw_brackets(line):
    body = "have hs := h\n" + line + "\nexact hs"
    assert propose(RW, body, diagnostic(RW, 1, MISSING, col=8), CATALOGUE) is None


@pytest.mark.parametrize("catalogue", [[], ["Other.normSq_eq_norm_sq"], ["Complex.ext"]])
def test_rw_requires_a_matching_local_catalogue_entry(catalogue):
    assert propose(RW, RW_BODY, diagnostic(RW, 1, MISSING, col=8), catalogue) is None


@pytest.mark.parametrize("before,receiver,line", [
    ("rintro h", "h", "have hcount : s.Countable := h.image (fun z : X => dist x z)"),
    ("intro hcount", "hcount", "  (hcount.image f).mono (Ioo_subset_Icc_self.trans hinterval)"),
    ("classical\nrintro hc", "hc", "  exact hc.image f"),
])
def test_countable_image_keeps_the_introduced_receiver_and_all_unrelated_text(before, receiver, line):
    middle = "have himage := isPreconnected_univ.image f hf.continuousOn"
    body = "\n".join((before, middle, line, "exact hfinal"))
    raw = diagnostic(COUNT, before.count("\n") + 2, FIELD, col=2 + line.index(receiver + ".image"))
    raw += diagnostic(COUNT, before.count("\n") + 3, "unknown constant 'Countable.of_injective'")
    direct = body.replace(line, line.replace(receiver + ".image", "Set.Countable.image " + receiver))
    typed = before + f"\nchange (univ : Set X).Countable at {receiver}" + body[len(before):]
    assert edits(COUNT, body, raw) == (direct, typed)


@pytest.mark.parametrize("body", [
    "intro h\nexact hh.image f",
    "intro h\nexact h.image_extra f",
    "intro h\nexact h.image' f",
    "intro h\nexact other.h.image f",
    "intro h\nexact (h.image f).union (h.image g)",
    "intro h\nexact g f -- h.image f",
    "intro h\nexact g /- h.image f -/ f",
    "-- intro h\nexact h.image f",
    "  intro h\n  exact h.image f",
    "exact g\nexact h.image f\nintro h",
])
def test_receiver_must_be_the_exact_introduced_name_on_the_error_line(body):
    assert propose(COUNT, body, diagnostic(COUNT, 1, FIELD), CATALOGUE) is None


def test_receiver_does_not_guess_between_multiple_introductions():
    body = "intro h\nintro h\nexact h.image f"
    assert propose(COUNT, body, diagnostic(COUNT, 2, FIELD), CATALOGUE) is None


@pytest.mark.parametrize("claim", [
    "¬ Countable (s : Set X)",
    "Countable (univ : Set X)",
    "True -- ¬ Countable (univ : Set X)\n",
    "True /- ¬ Countable (univ : Set X) -/",
])
def test_receiver_requires_the_original_negative_universal_set_goal(claim):
    row = dict(COUNT, formal_statement="theorem unrelated {X : Type*} : " + claim + " := sorry")
    assert propose(row, IMAGE_BODY, diagnostic(row, 1, FIELD, col=31), CATALOGUE) is None


@pytest.mark.parametrize("row,body,output", [
    (EXT, EXT_BODY, ext_output()),
    (RW, RW_BODY, diagnostic(RW, 1, MISSING, col=8)),
    (COUNT, IMAGE_BODY, diagnostic(COUNT, 1, FIELD, col=31)),
])
def test_never_falls_through_a_different_leading_error(row, body, output):
    first = diagnostic(row, 0, "unknown identifier 'local_name'")
    assert propose(row, body, first + output, CATALOGUE) is None
    assert propose(row, body, diagnostic(row, 0, "unsolved goals") + output, CATALOGUE) is None
    assert propose(row, body, "", CATALOGUE) is None
    assert propose(row, body, output.replace("<proof>", "dependency.lean"), CATALOGUE) is None


@pytest.mark.parametrize("row,body,message", [(RW, RW_BODY, MISSING), (COUNT, IMAGE_BODY, FIELD)])
@pytest.mark.parametrize("wrong_index", [-1, 0, 2, 12])
def test_no_nearest_line_fallback(row, body, message, wrong_index):
    assert propose(row, body, diagnostic(row, wrong_index, message), CATALOGUE) is None


@pytest.mark.parametrize("message", [
    FIELD.replace("Countable.image", "Countable.preimage"),
    FIELD.replace("Countable.image", "Other.Countable.image"),
    "unknown constant 'Countable.image'",
    "invalid field notation",
    "unknown identifier 'h'",
])
def test_unrelated_field_errors_and_local_names_do_not_trigger(message):
    assert propose(COUNT, IMAGE_BODY, diagnostic(COUNT, 1, message, col=31), CATALOGUE) is None


def test_later_usage_is_counted_only_after_certified_success(monkeypatch):
    from ha_hegel_b2 import local_retry as lr
    replies = [dict(turn=t, elapsed_sec=t, verification=dict(proved=t == 3),
                    usage=dict(input_tokens=100*t, cached_input_tokens=25*t))
               for t in range(1, 4)]
    monkeypatch.setattr(lr, 'records', lambda: [('flat', 1, {}, replies)])
    plan = {'cases': [dict(arm='flat', i=1, t=t, keys=dict(direct='no', receiver='yes'))
                      for t in (1, 2)]}
    trials = {'no': dict(proved=False, timed_out=True, seconds=2),
              'yes': dict(proved=True, timed_out=False, seconds=3)}
    rows = lr.account(plan, trials)
    direct, typed = (rows[m]['flat'] for m in lr.METHODS)
    assert direct['counts']['timeouts'] == 2 and not direct['later_replies']
    assert direct['counts']['check_seconds'] == 4
    assert typed['counts']['checks'] == 1 and typed['later_replies'] == [[1, 2], [1, 3]]
    assert typed['counts']['input_tokens'] == 500 and typed['counts']['cached_input_tokens'] == 125
    assert typed['counts']['replay_pass'] == direct['counts']['original_pass'] == 1
