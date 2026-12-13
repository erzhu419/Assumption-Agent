"""Offline CEPR intervention. A local win may have displaced a viable predecessor."""
from .engine import HegelCEPREngine, _public_contract
from .inquiry import QuestionSession, Unresolved
from .return_evidence import ReturnQuestion, comparable, consensus, method_forecasts
from .suites import QUEUE_COMPONENT, verification_scope
from .types import canonical_sha256


def single_edit(active, other, selected, locked, previous=()):
    if set(active)!=set(other):
        return False
    changes={k for k in active if active[k]!=other[k]}
    return (len(changes)==1 and not changes.intersection(locked) and
            not any(n.coupled_components and ({k}|set(n.coupled_components)) & changes
                    for k,n in (*selected.items(),*previous)))


class RecallStudy(HegelCEPREngine):
    """Ask whether to recheck an old program before requesting an entirely new one.

    Both the reference and the intervention remember public comparisons. Only
    the intervention can change a decision. Never substitute an unverified draft.
    """
    def __init__(self, method):
        super().__init__()
        self.method=method
        self.mode="reference"
        self.pending=[]
        self.events=[]
        self.last_question=None

    def _remember(self, view, active, result):
        new=result.components
        if (not result.public_verdict.completed or new==active
                or not any(w.view.step_idx==view.step_idx and w.components==new
                           and not w.anchor.revoked for w in self._history)):
            return
        old=[w for w in self._history if w.admittance.completed and not w.anchor.revoked
             and comparable(w.view,view) and _public_contract(w.view)==_public_contract(view)]
        if not any(w.components==active for w in old):
            return
        q=ReturnQuestion(view,dict(active),dict(new))
        with verification_scope(historical=True):
            data=q.freeze([w.view for w in old],None)
        if any(r["winner"]=="unresolved" for r in data["prior"]):
            return
        # A transfer cannot rely on a feature absent from the new instrument.
        decisions={consensus(method_forecasts(dict(data,motion=x)),self.method["rules"])
                   for x in (False,True)}
        if len(decisions)!=1 or None in decisions:
            return
        votes=[r["winner"] for r in data["prior"] if r["winner"] in ("raw","revised")]
        record=dict(raw=data["raw"],revised=data["revised"],origin=data["batch"],
                    inputs=data["training_inputs"],witnesses=[p["batch"] for p in data["prior"]],
                    source=self.method["source"],forecast=decisions.pop(),
                    first=votes[0] if votes else "revised")
        self.pending.append((q,record,canonical_sha256(record)))
        self.events.append(dict(action="opened",**record))

    def _recover(self, view, active, observed):
        if (observed.passed or not observed.safety_verified or observed.safe_abstention
                or observed.abstained_cases or not view.public_train_cases
                or not view.val_slice_verifier or not view.twin_verifier
                or not view.public_val_slices or not view.feasible_twin_cases):
            return None
        selected=self._route(self._graph,view.observable_contexts)[2]
        witnesses={w.view.input_digest():w for w in self._history
                   if not w.anchor.revoked and w.admittance.completed}
        for q,record,digest in reversed(self.pending):
            if (q.revised!=active or not comparable(q.origin,view)
                    or _public_contract(q.origin)!=_public_contract(view)
                    or not view.observation_digests().isdisjoint(record["inputs"])):
                continue
            if (canonical_sha256(record)!=digest or canonical_sha256(q.raw)!=record["raw"]
                    or canonical_sha256(active)!=record["revised"]
                    or record["source"]!=self.method["source"]
                    or any(k not in witnesses for k in record["witnesses"]+[record["origin"]])
                    or not any(witnesses[k].components==q.raw for k in record["witnesses"])
                    or witnesses[record["origin"]].components!=active):
                return None
            log=dict(action="check",old=record["raw"],active=record["revised"],decision=digest,
                     batch=view.input_digest(),status="unscheduled")
            self.events.append(log)
            if self.mode=="learned" and record["forecast"]!="raw":
                return None
            if self.mode=="first" and record["first"]!="raw":
                return None
            locked=view.sentinel_components|{QUEUE_COMPONENT}
            ids={node for k in record["witnesses"] if witnesses[k].components==q.raw
                 for node in witnesses[k].node_ids.values()}
            prior_nodes=[(k,n) for k,nodes in self._graph.nodes.items() for n in nodes if n.node_id in ids]
            if (ids!={n.node_id for _,n in prior_nodes}
                    or any(n.status=="revoked_poisoned" for _,n in prior_nodes)):
                log["status"]="invalid_predecessor"
                return None
            if not single_edit(active,q.raw,selected,locked,prior_nodes):
                log["status"]="not_single_edit"
                return None
            session=self.last_question=QuestionSession(digest,flat=self.mode=="flat_check")
            session._ask("recover","Can a previous executable replace the failing parent?")
            session._ask("premise","Is the prior explanation scheduled for rechecking?")
            session._answer("premise",1,"leaf",dict(**record,mode=self.mode))
            session._ask("test","Does the predecessor explain the current contradiction?",
                         depends_on=["premise"],required_measurements=("current",))
            session._require("recover",["test"])
            if not session._read("premise"):
                return None
            candidate=dict(q.raw)
            check=self._record_check(view,candidate,view.public_verifier(candidate))
            log.update(status="failed_training",passed=check.completed)
            if not check.safety_verified or check.abstained_cases or check.safe_abstention:
                log["status"]="inconclusive_or_unsafe"
                return None
            session._observe("test",{"current":1},int(check.completed))
            session._answer("test",int(check.completed),"mid",log.copy())
            if not session._read("test"):
                return None
            targets=frozenset(active.keys()-locked)
            graph=self._project(view,candidate,targets,(),True)
            diagnostic=self._screen(view,graph,candidate,active)
            if diagnostic:
                log["status"]=diagnostic.get("source","veto")
                return None
            if self._route(graph,view.observable_contexts)[:2]!=("IN_SUPPORT",candidate):
                log["status"]="route_rejected"
                return None
            with verification_scope(targets,historical=True):
                gate=self._retention(graph,view,targets,candidate)
            if not gate.passed or gate.newly_revoked_node_ids or gate.newly_revoked_anchor_ids:
                log["status"]=gate.reason or "needs_revocation"
                return None
            session._answer("recover",1,"root",dict(candidate=record["raw"],input=view.input_digest()))
            if self.mode=="withdraw_test":
                session.forest=session.forest.without_node_version("test",1)
            try:
                if not session._read("recover"):
                    return None
            except Unresolved:
                log["status"]="withdrawn"
                return None
            # A successful check alone cannot overrule a deployment veto.
            if not self._commit(graph,view,candidate,targets,check,gate):
                log["status"]="commit_rejected"
                return None
            log["status"]="restored"
            return candidate,check
        return None

    def _revise(self,view,proposer,account,active,observed,diagnostic):
        if self.mode!="reference" and not diagnostic:
            recovered=self._recover(view,active,observed)
            if recovered:
                candidate,check=recovered
                return self._result(candidate,check,"IN_SUPPORT",account)
        result=super()._revise(view,proposer,account,active,observed,diagnostic)
        if (observed.safety_verified and not observed.passed and not diagnostic
                and not observed.safe_abstention and not observed.abstained_cases):
            self._remember(view,active,result)
        return result
