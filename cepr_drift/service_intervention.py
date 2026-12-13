"""Design conditional experiments from two learned relations and their forecasts."""
from collections import Counter
from functools import lru_cache

from .identification import Choice
from .inquiry import QuestionSession, Unresolved
from .service_design import entropy
from .service_research import CELLS, schedule
from .suites.service_preview import Dispatch, SLOTS, TRIALS
from .suites.service_shift import MENU
from .types import canonical_sha256


def _mask(truths):
    return sum(1<<i for i,b in enumerate(truths) if b)


def _unlock(a, value):
    lane = int(MENU[a][0]=="right")
    return 1 << (lane + 2*int(not value))


class ShiftPlan:
    """Finite DP over candidate (rule, input) worlds and public edit permissions."""
    def __init__(self, rules, *, strict=True):
        if (len(rules)!=2 or len(set(rules))!=2 or
                any(len(r)!=len(CELLS) or any(type(x) is not int or not 0<=x<=4
                                               for x in r) for r in rules)):
            raise ValueError("two distinct service functions required")
        self.rules = rules
        self.strict = strict
        worlds = [(k,l,r) for k in range(2) for l,r in CELLS]
        self.initial = (1<<len(worlds))-1
        dates = tuple(rules[k][5*l+r] for k,l,r in worlds)
        self.answers = tuple(_mask(x==v for x in dates) for v in range(5))
        self.private = (_mask(k for k,_,_ in worlds),) + tuple(
            _mask(x>=t for x in dates) for t in SLOTS)

        def predict(world, action):
            k,l,r = world
            lane, slot = int(action[0]=="right"), action[-1]
            if len(action)==2:
                return (l,r)[lane]>=slot
            pair = [l,r]
            pair[lane] += action[1]
            # These invalid cells are excluded by elementary receipts before use.
            return 0<=pair[lane]<=4 and rules[k][5*pair[0]+pair[1]]>=slot

        self.columns = tuple(_mask(predict(w,a) for w in worlds) for a in MENU)
        self.choose = lru_cache(None)(self._choose)
        self.votes = lru_cache(None)(self._votes)

    def _votes(self, state):
        return Counter({i:(state & m).bit_count() for i,m in enumerate(self.answers) if state&m})

    def options(self, state, safe, edits):
        for a, col in enumerate(self.columns):
            positive = state & col
            negative = state ^ positive
            extra = a>=len(TRIALS)
            if not negative or not positive:
                # A determined elementary receipt may still be needed to
                # unlock an edit. Never treat an inferred bound as a receipt.
                if extra or not edits or (safe & _unlock(a,int(bool(positive)))):
                    continue
            if extra:
                if not edits or not safe & (1<<((a-len(TRIALS))//4)):
                    continue
                if self.strict and any((m & state) in (positive,negative) for m in self.private):
                    continue
            yield a, ((negative, safe if extra else safe|_unlock(a,0)),
                      (positive, safe if extra else safe|_unlock(a,1)))

    def _choose(self, state, safe, left, edits):
        votes = self.votes(state)
        mass = state.bit_count()
        best = Choice(mass if len(votes)==1 else 0, 0, None)
        correct = max(votes.values())
        if not left or len(votes)==1:
            return best, correct
        for a, branches in self.options(state,safe,edits):
            remaining = min(left-1, edits-int(a>=len(TRIALS)))
            children = [self.choose(s,u,left-1,remaining) for s,u in branches if s]
            gain = sum(child.identified_mass for child,_ in children)
            hits = sum(n for _,n in children)
            cost = mass+sum(child.weighted_cost for child,_ in children)
            if (gain,hits,-cost)>(best.identified_mass,correct,-best.weighted_cost):
                best,correct = Choice(gain,cost,a),hits
        return best,correct

    def action(self, state, safe, left, edits, greedy):
        if not greedy:
            return self.choose(state,safe,left,min(left,edits))[0].action
        if not left or len(self.votes(state))==1:
            return None
        options = list(self.options(state,safe,edits))
        if greedy == "delayed" and left>1:
            options = [(i,b) for i,b in options if i<len(TRIALS)] or options
        scores = ((round(sum(entropy(self.votes(s)) for s,_ in branches if s),12),a)
                  for a,branches in options)
        return min(scores,default=(0,None))[1]


class ShiftInquiry(QuestionSession):
    """An edit is a child experiment. Its answer must precede the next choice."""
    def __init__(self, desk, plan, *, flat=False, greedy=False, edits=5, erase=False):
        if not plan.strict or desk.used or not 0<=edits<=5:
            raise ValueError("expected strict plan, fresh port and bounded edits")
        super().__init__(canonical_sha256([desk.bank,desk.prior,plan.rules,greedy,edits,erase]),flat=flat)
        self.desk, self.plan = desk, plan
        self.greedy, self.edits, self.erase = greedy, edits, erase
        self._ask("dispatch","Which four-slot assignment follows under the surviving rules?")

    def run(self):
        plan,desk = self.plan,self.desk
        state,safe,edits = plan.initial,0,self.edits
        trace,tape,previous = [],[],None
        while desk.remaining:
            a = plan.action(state,safe,desk.remaining,edits,self.greedy)
            if a is None:
                break
            branches = dict(plan.options(state,safe,edits))[a]
            leaf,mid = "test"+str(len(tape)), "update"+str(len(tape))
            premise = [previous] if previous else []
            self._ask(mid,"Which competing explanations survive the proposed test?",depends_on=premise)
            self._require("dispatch",[mid])
            self._ask(leaf,"Is the second executable accepted by the trial?",
                      required_measurements=("action",))
            self._require(mid,premise+[leaf])
            event = dict(action=MENU[a], prior=state, forecasts=[s for s,_ in branches],
                         remaining=desk.remaining)
            trace.append(event)
            changed = a>=len(TRIALS)
            observed = desk.trial(MENU[a],desk.bank[1])
            # For the ablation, the missing value is known before replanning.
            # No post-result control flow or stopping time is imported.
            y = -1 if changed and self.erase else int(observed)
            self._observe(leaf, {"action":a}, y)
            self._answer(leaf,y,"leaf",event)
            answer = self._read(leaf)
            tape.append((a,answer))
            if answer==-1:
                edits = 0
            else:
                state,safe = branches[answer]
                edits -= int(changed)
            self._answer(mid,state,"mid",dict(value=answer))
            state = self._read(mid)
            if not state:
                raise Unresolved("no surviving worlds")
            previous = mid
        possible = plan.votes(state)
        duration = max(possible,key=lambda x:(possible[x],-x))
        self._answer("dispatch",duration,"root",dict(remaining=state))
        draft = Dispatch(desk.bank,schedule(self._read("dispatch")))
        return draft,tuple(tape),dict(trace=trace, feasible=sorted(possible),
                                      identified=len(possible)==1, remaining=state)
