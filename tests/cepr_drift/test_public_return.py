from dataclasses import dataclass, replace
import pytest

from cepr_drift.return_evidence import ReturnQuestion, predict
from cepr_drift.types import EpisodePublicView, ObservableContext, VerifierVerdict


@dataclass
class Public:
    step_idx: int
    grid: str
    target: str
    scope: str = "one"
    track_name = "a"
    suite_name = "b"
    input_digest = EpisodePublicView.input_digest
    observation_digests = EpisodePublicView.observation_digests

    @property
    def observable_contexts(self):
        return (ObservableContext.from_mappings(schema_signature=self.scope),)

    @property
    def public_train_cases(self):
        return (dict(grid_spec=dict(name=self.grid), preferred_steps=self.target),) if self.target else ()

    def public_verifier(self, program):
        if self.target=="unavailable":
            return VerifierVerdict(False,(),0,False,(),"",is_infra_error=True)
        ok=self.target==program["program"]
        return VerifierVerdict(True,(),float(ok),ok,(),"")

    def twin_verifier(self, program):
        raise AssertionError("do not consume a twin")


def test_only_first_fresh_same_scope_result_counts():
    start=Public(1,"s","current")
    old=Public(0,"a","old")
    question=ReturnQuestion(start,dict(program="old"),dict(program="current"))
    result=question.freeze([old],True)
    assert result["forecasts"]["protect_history"]=="raw"
    assert result["forecasts"]["motion"]=="revised"
    later=[Public(2,"s","old"),Public(3,"b","old","new"),Public(4,"c",""),
           Public(5,"a","current"),Public(6,"d","current"),Public(7,"e","old")]
    assert question.check(result,later[:4]) is None
    assert question.check(result,later[::-1])["step"]==6
    with pytest.raises(ValueError):
        question.freeze(later,False)
    with pytest.raises(ValueError):
        replace(question,revised=dict(program="other")).check(result,later)


def test_outage_cannot_be_scored_as_evidence_or_skipped():
    q=ReturnQuestion(Public(4,"s","current"),dict(program="old"),dict(program="current"))
    f=q.freeze([Public(1,"a","unavailable")],False)
    assert f["forecasts"]["protect_history"] is None
    actual=q.check(f,[Public(5,"b","unavailable"),Public(6,"c","current")])
    assert actual["step"]==5 and actual["winner"]=="unresolved"


def test_matching_training_return_cannot_be_counted_twice():
    q=ReturnQuestion(Public(4,"s","current"),dict(program="old"),dict(program="current"))
    prior=[Public(k,"a","current") for k in (0,1,2)]
    frozen=q.freeze(prior,False)
    assert len(frozen["prior"])==1
    assert frozen["forecasts"]["require_witness"]=="revised"
    assert predict([dict(winner="raw"),dict(winner="revised")],False)["require_witness"] is None


def test_minimal_rivals_do_not_resolve_by_model_or_private_grade():
    from cepr_drift.return_evidence import method_forecasts
    base=dict(prior=[dict(winner="revised"),dict(winner="raw")],motion=False)
    a=method_forecasts(base)
    assert a==method_forecasts(dict(**base, step_idx=20, score=-1, model="other"))
    assert a["support"]==a["conflict"]=="revised"
    assert a["support_majority"]==a["opposition_majority"]=="raw"
    assert not any(method_forecasts(dict(prior=[dict(winner="unresolved")],motion=True)).values())


def test_distinct_drafts_are_not_distinct_environment_returns():
    from cepr_drift.return_evidence import screen_methods
    a=dict(batch="one",rules={"x":"raw","y":"revised"},actual=dict(batch="two",winner="raw"))
    b=dict(batch="other",rules={"x":"revised","y":"revised"},actual=dict(batch="more",winner="revised"))
    evidence=screen_methods([a,a,b,dict(a,actual=None)])
    assert len(evidence["groups"])==2 and evidence["compatible"]==["x"]
    assert evidence["groups"][0]["held_out_votes"]==[None,None]
    assert evidence["groups"][1]["held_out_votes"]==["revised"]
    assert screen_methods([a,dict(a,actual=dict(batch="two",winner="revised"))])["compatible"]==[]


def test_changed_forecast_detected_and_underdetermination_retained():
    from cepr_drift.return_evidence import consensus, freeze_condition, method_forecasts, screen_methods
    item=dict(prior=[],motion=False,batch="x",actual=dict(batch="y",winner="raw"))
    item["rules"]=method_forecasts(item)
    source=dict(rows=[item],summary=screen_methods([item]))
    rules=freeze_condition(source)["rules"]
    assert consensus(item["rules"],rules)=="raw"
    assert consensus(item["rules"],[]) is None
    assert consensus(item["rules"],["always","never"]) is None
    item["rules"]["never"]="revised"
    with pytest.raises(ValueError,match="guard mismatch"):
        freeze_condition(source)


def test_frozen_input_round_trip_preserves_source_groups():
    import json
    from cepr_drift.return_evidence import freeze_condition, method_forecasts, screen_methods
    item=dict(prior=[],motion=False,batch="x",actual=dict(batch="y",winner="raw"))
    item["rules"]=method_forecasts(item)
    source=dict(rows=[item],summary=screen_methods([item]))
    assert freeze_condition(source)==freeze_condition(json.loads(json.dumps(source)))


def test_domain_shift_forbids_motion_and_compares_first_witness():
    from scripts.cepr_drift.query_transfer import controls
    history=[dict(winner=w) for w in ("raw","revised")]
    r=controls({"rules":["not_opposition_majority"]},history)
    assert r["frozen"]==r["majority"]=="revised"
    assert r["first"]=="raw"
    with pytest.raises(ValueError,match="unavailable"):
        controls({"rules":["motion"]},history)


def test_vote_equivalence_under_all_short_histories():
    from itertools import product
    from scripts.cepr_drift.query_transfer import controls
    for n in range(5):
        for seq in product(("raw","revised","both","neither"),repeat=n):
            r=controls({"rules":["not_opposition_majority"]},[dict(winner=w) for w in seq])
            assert r["frozen"]==r["majority"]


def test_minimal_disagreement_between_anchor_and_majority():
    from scripts.cepr_drift.order_identification import contrasts, archive
    bank={"rules":["not_opposition_majority"]}
    differences=contrasts(bank)
    assert "majority" not in differences
    assert differences["first"]["prior"]==("raw","revised")
    assert differences["recent"]["prior"]==("revised","raw")
    sample=dict(batch="a",actual=dict(batch="b",winner="raw"),prior=[])
    with pytest.raises(ValueError,match="different outcomes"):
        archive(bank,[sample,dict(sample,actual=dict(batch="b",winner="revised"))])
