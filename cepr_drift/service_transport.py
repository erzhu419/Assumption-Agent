"""Does a reversible trial use the regular service rule? Public evidence only."""
from dataclasses import dataclass
from itertools import product

from .service_research import CELLS, schedule
from .suites.service_preview import SLOTS

# A separate hypothesis about the instrument, not about a particular job.
MAPS = tuple(product((0,1),repeat=2))
ALL = (1<<len(MAPS))-1
SAME = 1<<MAPS.index((0,1))


@dataclass(frozen=True)
class Predictions:
    """A frozen dispatch and possible regular schedules under each mapping."""
    choices: tuple
    dates: tuple

    def check(self, prior, slot, passed):
        """Constrain release now, return a new premise for the *next* job.

        Zero prior records an already refuted stable family. It remains
        refuted and uses the full per-job envelope for selective release.
        """
        if (type(slot) is not int or slot not in SLOTS or type(passed) is not bool
                or type(prior) is not int or not 0<=prior<=ALL):
            raise ValueError("bad prior or unbound confirmation")
        y = self.choices[slot-1] ^ int(not passed)
        survivors = 0
        feasible = set()
        for i,dates in enumerate(self.dates):
            if (prior or ALL) & (1<<i):
                compatible = {n for n in dates if (n>=slot)==y}
                if compatible:
                    survivors |= 1<<i
                    feasible.update(compatible)
        release = bool(passed and feasible and all(schedule(n)==self.choices for n in feasible))
        return release, prior & survivors


def predict(plan,tape,choices):
    """Reconstruct from paid trials without reading target, regime or check."""
    if len(tape)>5 or len(set(a for a,_ in tape))!=len(tape):
        raise ValueError("malformed trials")
    state,safe=plan.initial,0
    for a,v in tape:
        if type(a) is not int or type(v) is not int or v not in (0,1):
            raise ValueError("missing observation")
        options=dict(plan.options(state,safe,5))
        if a not in options:
            raise ValueError("unsupported trial")
        state,safe=options[a][v]
        if not state:
            raise ValueError("impossible outcome")
    if tuple(choices) not in [schedule(i) for i in range(5)]:
        raise ValueError("invalid frozen schedule")
    size=len(CELLS)
    worlds=[divmod(w,size) for w in range(size*2) if state & (1<<w)]
    return Predictions(tuple(choices),tuple(
        frozenset(plan.rules[f[k]][c] for k,c in worlds) for f in MAPS))
