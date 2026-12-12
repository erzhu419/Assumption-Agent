"""One offline proof edit per matching current error on the exposed B2 archive.

The two methods share the same rewrite and ext rules. Only the receiver
treatment differs. No runner import calls, state changes or model requests.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from . import diagnostic_repair as repair, lean_verifier as lv, one_check, paired
from .checkpoint import digest, write_json
from .prefix_replay import check
from .temporal_lemma import ARMS, PILOT, prepare

CATALOGUE = "2ea71bc711459d298d400c9b08ad2e46f9990c1f9c9302fcd89c92cd2cb5f800"
METHODS = ("direct", "receiver")
_FIELD = "invalid field notation, function 'Countable.image' does not have argument with type"
_TARGET = re.compile(r"¬\s*Countable\s+(\(univ : Set [A-Za-z][\w']*\))\s*:=\s*$")


def propose(row, body, raw, catalogue):
    """Read only the current candidate, displayed diagnostics and static names."""
    diagnostics = list(lv._DIAGNOSTIC.finditer(raw))
    d = next((m for m in diagnostics if m['severity'] == 'error'), None)
    if d is None or d['source'] != '<proof>':
        return None
    statement = row["formal_statement"]
    try:
        statement_code = lv.mask_proof_text(statement)
        code = lv.mask_proof_text(body)
    except ValueError:
        return None
    slot = lv._PLACEHOLDER.search(statement_code)
    if not slot:
        return None
    start = (row['header'] + '\n\n' + statement[:slot.start('proof')] + 'by\n').count('\n') + 1
    k = int(d['line']) - start
    lines = body.split('\n')
    if not (0 <= k < len(lines)) or lines[k] != code.split('\n')[k]:
        return None
    line, msg = lines[k], d['message']

    if msg.startswith(_FIELD):
        target = _TARGET.search(statement_code[:slot.start('proof')])
        sites = list(re.finditer(r"(?<![\w.'])([a-zA-Z][\w']*)\.image(?=\s)", line))
        if not target or len(sites) != 1:
            return None
        site, = sites
        name = site[1]
        # Only the leading single-name intro in the observed negative goal.
        j = next((i for i, s in enumerate(lines) if s not in ('', 'classical')), None)
        if j is None or j >= k or lines[j] not in ('intro '+name, 'rintro '+name):
            return None
        if re.search(r"(?<![\w.'])"+re.escape(name)+r"(?![\w'])", '\n'.join(lines[j+1:k])):
            return None
        direct = lines.copy()
        direct[k] = line[:site.start()] + 'Set.Countable.image ' + name + line[site.end():]
        lines.insert(j+1, f'change {target[1]}.Countable at {name}')
        return 'image', '\n'.join(direct), '\n'.join(lines)

    if m := re.fullmatch(r"unknown identifier '([a-zA-Z][\w']*)'", msg):
        name = m[1]
        warning = f"`ext` did not consume the patterns: [{name}]"
        if (not k or lines[k-1] != f'ext {name} : 1' or
                code.split('\n')[k-1] != lines[k-1] or
                not re.search(r"(?<![\w.'])"+re.escape(name)+r"(?![\w'])", line) or
                not any(w['severity']=='warning' and w['source']=='<proof>' and
                        w['message']==warning and int(w['line'])==int(d['line'])-1
                        and w.start()<d.start() for w in diagnostics)):
            return None
        lines[k-1] = f'ext {name}'
        fixed = '\n'.join(lines)
        return 'ext', fixed, fixed

    if m := repair.UNKNOWN.fullmatch(msg):
        case = dict(missing=m[1], line=k+1)
        if not re.fullmatch(r"\s*rw\s*\[[^\]]+\].*", line) or '←' in line:
            return None
        edit = one_check.proposal(case, catalogue)
        if edit:
            try:
                fixed = repair.substitute(body, case, **edit)
            except ValueError:
                return None
            return 'rewrite', fixed, fixed
    return None


def records():
    rows, _, _, hashes = prepare()
    if digest(hashes) != paired.load()[1]['pilot_receipts']:
        raise ValueError('Receipt roster drift')
    for arm in ARMS:
        for i, row in enumerate(rows, 1):
            key = f'arm_{arm}/{i:03d}-{arm}.json'
            raw = (PILOT / key).read_bytes()
            if sha256(raw).hexdigest() != hashes[key]:
                raise ValueError('Receipt drift')
            yield arm, i, row, json.loads(raw)['attempts']


def freeze():
    src = paired.ROOT / 'workflow/03_diagnosis/batch_025_one_check_repair/catalogue.json'
    catalogue = json.loads(src.read_text())
    if digest(catalogue) != CATALOGUE:
        raise ValueError('Catalogue drift')
    counts, variants, jobs = Counter(), [], {}
    for arm, i, row, attempts in records():
        for a in attempts:
            counts['attempts'] += 1
            if a['verification']['proved']:
                continue
            counts['failures'] += 1
            body = a['proof_body']
            raw = a['verification']['raw_output']
            choices = propose(row, body, raw, catalogue)
            if not choices:
                continue
            rule, *programs = choices
            counts[rule] += 1
            keys = {}
            for method, fixed in zip(METHODS, programs, strict=True):
                if fixed == body:
                    raise ValueError('No edit')
                key = digest([row, fixed])
                jobs[key] = row, fixed
                keys[method] = key
            variants.append(dict(arm=arm, i=i, t=a['turn'], rule=rule,
                                 before=digest([row, body, raw]), keys=keys))
    if not 0 < len(jobs) <= 16:
        raise ValueError('Unexpected candidate count')
    return dict(counts=counts, cases=variants, catalogue=CATALOGUE,
                script=sha256(Path(__file__).read_bytes()).hexdigest()), jobs


def account(plan, results):
    """Cut the archived trajectory only after a successful local replay."""
    roster = list(records())
    index = {(c['arm'], c['i'], c['t']): c['keys'] for c in plan['cases']}
    report = {}
    for method in METHODS:
        arms = {}
        for arm in ARMS:
            repaired, skipped, counts = [], [], Counter()
            for group, i, _, attempts in roster:
                if group != arm:
                    continue
                counts['recorded'] += len(attempts)
                counts['original_pass'] += int(attempts[-1]['verification']['proved'])
                for t, a in enumerate(attempts, 1):
                    if a['turn'] != t:
                        raise ValueError('Non-contiguous archive')
                    if a['verification']['proved']:
                        counts['replay_pass'] += 1
                        break
                    if (arm, i, t) not in index:
                        continue
                    r = results[index[arm, i, t][method]]
                    counts['checks'] += 1
                    counts['check_seconds'] += r['seconds']
                    counts['timeouts'] += int(r['timed_out'])
                    if r['proved']:
                        counts['replay_pass'] += 1
                        repaired.append([i, t])
                        for later in attempts[t:]:
                            skipped.append([i, later['turn']])
                            counts['model_seconds'] += later['elapsed_sec']
                            counts.update(later['usage'])
                        break
            arms[arm] = dict(counts=counts, repaired=repaired, later_replies=skipped)
        report[method] = arms
    return report


def run(dest):
    plan, jobs = freeze()
    dest.mkdir(exist_ok=False)
    write_json(dest/'design.json', plan)
    print(digest(plan), len(jobs), flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=3) as pool, (dest/'checks.jsonl').open('x') as out:
        futures = [pool.submit(check, k, j) for k, j in jobs.items()]
        for task in futures:
            r = task.result()
            print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
            results[r['key']] = r
    report = account(plan, results)
    write_json(dest/'report.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
