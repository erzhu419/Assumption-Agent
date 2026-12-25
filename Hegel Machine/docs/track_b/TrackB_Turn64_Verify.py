#!/usr/bin/env python3
"""Read-only Turn 64 verifier. Use a trusted copy of Hegel Machine at the pinned commit.
Supply --evidence with 272 and the two original CSVs. --history checks the old
calibration witnesses against the two Turn 60 inputs. --calibration independently
regenerates all predictions. --sealed-campaign is for the original operator root.
The default uses no SDK. No access to a provider, creation of grants or resealing.
"""
import argparse
from datetime import datetime
from decimal import Decimal as D, localcontext
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REV = '15a4111a1ca3293649f79b2fca1982964a3a61f0'
BUNDLE = '2bf9ea3b6475210a5a43af384d5f71db1bc450259a846016ae455642749b1166'
SESSION = '94e8a1a3-d62b-4aac-a008-d910bee09590'
LABEL = 'FAILED_SCIENTIFIC_DAY / TECHNICAL_PASSED / COMPLETE_2_SWEEP / RECONCILED'
def deny_network(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto', 'socket.bind'):
        raise RuntimeError('Network disabled')
sys.addaudithook(deny_network)

def check(ok, why):
    if not ok:
        raise ValueError(why)

def sha(raw):
    return sha256(raw).hexdigest()

def get(path, pin):
    raw = path.read_bytes()
    check(sha(raw) == pin, 'File digest differs: ' + str(path))
    return raw

def same(a, b):
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            same(x, y)
    else:
        check(isclose(a, b, abs_tol=2e-11, rel_tol=0), f'Calculation differs: {a} / {b}')

def verify_history(args, arc, old, grant):
    witnesses = arc['negative_branch_witnesses']
    pin = old['b2_r2_evidence']
    check(grant['calibration_sha256'] == pin['calibration_sha256'] == t.bridge_eval.CALIBRATION_SHA256,
          'different calibration lineage')
    curves=None
    if args.history:
        def previous(name):
            return get(args.history / name, old['inputs_sha256'][name])
        prior = json.loads(previous('b2_r2_verification_bundle.json'))['b2_day']['failed_sweep']
        csv = t.b2._read_csv_exact(previous('raw_sdk_response_req0.csv').decode())
        check(digest(prior) == pin['sweep_sha256'], 'old sweep')
        for w in witnesses:
            i = w['request0_index']
            data = csv.iloc[i].to_dict()
            r, = [x for x in prior['rows'] if x['index'] == i]
            check(t.bridge_eval._branch(data) == r['branch'] == 'neg'
                  and data['ir_3'] == w['ir_3'] and r['f'] == w['f'], 'old observed point')
        curves=historical_curves(prior,csv)
        old_rows=prior['rows']
        for idx in [95,109]:
            i=idx-4
            print('Turn 60 restore',idx,'raw f-V vs last four pre-probe',
                  s.SCALE*(old_rows[i]['e']-fmean(x['e'] for x in old_rows[i-5:i-1])))
        print('Turn 60 witnesses independently re-extracted from both pinned inputs')
    else:
        print('Using archived Turn 60 witness extract. Add --history to re-extract.')
    if args.draw:
        draw = json.loads(get(args.draw, arc['earlier_records_sha256']['261']))
        h = draw.pop('draw_document_sha256')
        check(h == digest(draw) and draw['commitment'] == grant['randomization_commitment']
              and draw['calendar_policy'] == grant['calendar_policy']
              and draw['expected_l1_plans_sha256'] == grant['plans_sha256'], 'draw')
    if args.proposal:
        orig = json.loads(get(args.proposal, arc['earlier_records_sha256']['266']))
        edit = set('authorized expires_utc grant_sha256 host_ntp_sync_confirmed host_ntp_sync_evidence '
                   'operator_authorization_ref pre_access_context provider_limits_confirmed '
                   'readback_and_start_positions_confirmed readback_and_start_positions_evidence'.split())
        check(orig['authorized'] is False and orig.keys() == grant.keys()
              and {k for k in grant if orig[k] != grant[k]} == edit, 'proposal delta')
    return {w['ir_3']:w['f'] for w in witnesses},curves

def authority(j, g, z):
    pub, b = j['v3_public'], j['v3_billing_reconciliation']
    start, end = [datetime.fromisoformat(pub[k+'_utc']) for k in ('started_on','completed')]
    intent, final = (j['transition_'+q]['state'] for q in '01')
    t.validate_v3_grant(g, now_utc=intent['intent_utc'])
    t.validate_v3_grant(g, now_utc=start)
    ntp = g['host_ntp_sync_evidence']
    taken = datetime.fromisoformat(ntp['observed_utc'])
    check(start.astimezone(t._ZURICH).hour >= 12 and start < end < datetime.fromisoformat(g['expires_utc'])
          and (datetime.fromisoformat(g['expires_utc'])-taken).total_seconds() == 600
          and 'WAIVER-TRACKB-V3-L1-120S-20261225-v1' in g['operator_authorization_ref']
          and g['settlement_skew_s'] == 0 and g['cross_host_skew_s'] == .25, 'activation')
    check(t.b1._transition(t._GENESIS, intent) == j['transition_0']
          and j['events'][0] == t._intent_event(intent)
          and intent['grant_sha256'] == g['grant_sha256']
          and intent['preflight_transaction_ids_sha256'] == s.TURN60_POSTFLIGHT_IDS_SHA256
          and t.b1._transition(intent, final) == j['transition_1'], 'transition')
    check(t.b1._acknowledgment(canon(j['transition_1']), final['receipt_sha256'])
          == j['transition_1_committed'].encode(), 'commit marker')
    check(all(pub[k] is True for k in ('technical_passed','replay_passed','reconciled','frozen'))
          and pub['passed'] is pub['escalation_ready'] is pub['authorized'] is False
          and pub['received'] == pub['attempted'] == pub['planned'] == 2
          and pub['retries'] == 0 and pub['block'] == t.L1, 'classification')
    stop = z['http_stop_response']
    check(stop == z['stop_response'] and all(stop[k] == v for k,v in z['opening_timing'].items())
          and stop['chamber_id'] == g['chamber_id'] and stop['started_on'] == start.timestamp()
          and stop['expires_on'] - stop['started_on'] == stop['duration_seconds'] == 120, 'stop')
    u, left = D(z['unused_seconds']), D(z['settlement_remaining_s'])
    refund, charge = b['transactions']
    check(b['matched'] and b['session_id'] == charge['session_id'] == refund['session_id']
          == stop['session_id'] == SESSION and refund['transaction_id'] != charge['transaction_id']
          and D(str(stop['unused_seconds'])) == u and 0 <= u <= min(D(120), left)
          and left-u == D(z['refund_headroom_s']) == D('0.650093911')
          and charge['kind'] == 'charge' and refund['kind'] == 'reconciliation'
          and b['charge'] == -charge['amount'] == 120
          and b['refund'] == stop['refund'] == refund['amount'] == int(u) == 39
          and 337 == b['wallet_before'] == intent['wallet_before']
          and 337-120 == charge['balance_after'] == 217
          and 217+39 == refund['balance_after'] == b['wallet_after'] == 256
          and b['net_debit'] == 81 and 0 < z['actual_close_s'] < 6, 'settlement')
    print('Historical grant, transitions, settlement arithmetic OK. Ceiling and page hashes supplied.')
    return intent, final

def wire(steps):
    # Exact expected tokens from bridge_timing.serialize, without instantiating the SDK.
    return [f'SET,{key},{float(value)}' if op == 'SET' else f'MSR,{key},0' for op,key,value in steps]

def acquisition(args, j, g, z, plan):
    evs, tm = j['events'], z['timing']
    check([x['event'] for x in evs] == ['intent','dispatch','raw_sealed','dispatch','raw_sealed','closed']
          and evs[-1]['interruption'] is evs[-1]['close_interruption'] is None, 'events')
    model = t.STRESS.observe(boot=tm['boot_s'])
    elapsed = tm['preopen_s'] + tm['boot_s']
    def boundary(a, completed):
        host = 1 - a['host_left_s']
        used = elapsed + host
        out = s.v3_boundary([plan],completed,elapsed=used,deadline_remaining=tm['deadline_s']-used,
                            host_spent=host,observed=model)
        for k in out:
            if k == 'floors':
                check(a[k] == out[k], 'rate floors')
            else:
                same(a[k], out[k])
    boundary(z['boot_admission'], 0)
    rows, payloads, opening = [], {}, None
    for q, steps in enumerate(plan):
        dispatch, event = evs[2*q+1:2*q+3]
        a, req = z['request_admissions'][q], tm['requests'][q]
        name = f'raw_sdk_response_req{q}.csv'
        path = args.evidence / name
        if not path.exists() and q == 0:
            path = args.evidence / 'raw_sdk_response_req0(1).csv'
        raw = payloads[name] = get(path, event['raw_sdk_sha256'])
        text = raw.decode()
        schema, part = t._numeric_rows_v3(t.L1,plan,q,t.b2._read_csv_exact(text),text)
        opening = s.validate_v3_request(t.L1,plan,q,part,opening=opening)
        check(len(part) == (176,160)[q] and len(steps) == (93,91)[q]
              and dispatch['session_id'] == SESSION and dispatch['retries'] == 0
              and dispatch['request'] == a['request'] == req['request'] == event['request'] == q
              and a['csv_roundtrip_verified'] and a['raw_filename'] == event['raw_filename'] == name
              and a['raw_sdk_sha256'] == sha(raw) and digest(schema) == event['schema_sha256']
              and digest(steps) == req['steps_sha256'] and digest(wire(steps)) == dispatch['plan_digest']
              and 0 < req['wall_s'] < 54, 'request metadata')
        for data in (dispatch['admission'], a['admission']):
            boundary(data,q)
        obs = s.v3_derive_timing(plan,q,part,req['wall_s'],model)
        check(obs == a['observation'] and dict(obs,boot=tm['boot_s']) == req['observed'], 'rates')
        model = model.observe(**obs)
        elapsed += req['wall_s']
        boundary(a['continuation'],q+1)
        rows.extend(part)
    targets = s.v3_frame_map(t.L1,plan)
    errs = [max(abs(r[f'angle_{i}_digital']-w[f'pol_{i}'])
                for r,w in zip(rows,targets,strict=True)) for i in [1,2]]
    print('336 x 100, both schemas and wire digests, 7 admissions OK. Encoder vs schedule', errs)
    return rows, payloads, opening

def custody(j, g, z, plan, payloads, intent, final):
    pairs = g['randomization_commitment']['paired_context_draw']
    deps = dict(causalchamber='1.0.0',requests='2.34.2',urllib3='2.8.1',pandas='3.1.2')
    pins = j['custody_manifest_file_sha256s']
    manifest = dict(protocol=s.PROTOCOL_V3, block=t.L1, intent_sha256=digest(intent),
        paired_context_draw=pairs, calendar_policy_sha256=digest(g['calendar_policy']), sha256=pins,
        dependencies=deps, schedule=plan, wire=list(map(wire,plan)), frames=s.v3_frame_map(t.L1,plan),
        committed_action=None, compatible_plans=[plan], primary='M2_roll16', shadows=['M1_open16','raw_v1'],
        window=16, phase=s.PHASE, references=[s.VIS1_REF,s.IR1_REF], support=s.SUPPORT, s1_config=s.S1_CONFIG,
        target=s.TARGET, scale=s.SCALE, health=s.HEALTH, gamma=s.GAMMA,
        thresholds=dict(encoder_consistency_deg=1.5,individual=.04,aggregate=.01,sensitivity=.01,
                        drift=.03,health=.05,wall_s=54.0))
    c = j['campaign_file_sha256']
    check(len(c) == 13 and len(pins) == 8 and all(c['l1/'+k] == h for k,h in pins.items()), 'inventory')
    for k in ['v3_public','v3_grant_copy','v3_billing_reconciliation']:
        payloads[k+'.json'] = canon(j[k])
    payloads['events.jsonl'] = b''.join(canon(x)+b'\n' for x in j['events'])
    payloads['v3_custody_manifest.json'] = canon(manifest)
    rebuilt = {'l1/'+k:raw for k,raw in payloads.items()}
    rebuilt.update({'transition-0.json':canon(j['transition_0']), 'transition-1.json':canon(j['transition_1']),
                    'transition-1.committed':j['transition_1_committed'].encode()})
    check(len(rebuilt)==10 and all(c[k] == sha(raw) for k,raw in rebuilt.items()), 'campaign digests')
    check(len(canon(manifest)) == 145685 and digest(manifest) == j['custody_manifest_sha256']
          and c['campaign.lock'] == sha(b''), 'custody')
    receipt = dict(intent, **j['v3_public'], wallet_after=256, session_id=SESSION,
        postflight_transaction_ids_sha256=j['v3_billing_reconciliation']['postflight_transaction_ids_sha256'],
        open_last4_mean_e=j['evaluation_summary']['open_last4_mean_e'],manifest_sha256=digest(manifest),
        open_last4_mean_e_by_method=j['evaluation_summary']['open_last4_mean_e_by_method'],
        paired_context_draw=pairs,calendar_policy_sha256=digest(g['calendar_policy']),
        timing_sha256=digest(z['timing']),evaluation_sha256=pins['v3_evaluation.json'],
        private_sha256=pins['v3_private.json'],billing_sha256=digest(j['v3_billing_reconciliation']))
    check(final == dict(receipt,receipt_sha256=digest(receipt))
          and final['private_sha256']==j['events'][-1]['private_sha256'], 'receipt')
    print('10 campaign payloads incl reconstructed manifest, plus empty-lock digest. Receipt',digest(receipt))

def science(j, rows, opening, look):
    # Both certificates precede reading any current-session evaluator outputs here.
    lit = rows[4:]
    check(len(lit)==332 and all(x['blue']==255 for x in lit), 'lit count')
    by = {(r['request'],r['index']):r for r in lit}
    gains, state = {}, ev.M2WindowState()
    for i,r in enumerate(lit):
        state = state.push(r)
        gains[r['request'],r['index']] = state.medians
        if i==15:
            first = state.medians
    for r in lit:
        lo,hi = s.SUPPORT[t.bridge_eval._branch(r)]
        for v,i in [gains[r['request'],r['index']],first,(s.VIS1_REF,s.IR1_REF)]:
            check(lo<=r['ir_3']*s.IR1_REF/i<=hi and lo<=r['ir_3']<=hi,'IR support')
    def bounds(r, med, V):
        check(t.bridge_eval._branch(r)=='neg','witness branch')
        u = r['ir_3']*s.IR1_REF/med[1]
        ends = max(x for x in look if x<=u), min(x for x in look if x>=u)
        return [(look[x]*med[0]/s.VIS1_REF-V)/s.SCALE for x in ends]
    restore = []
    for q,idx,n in [(0,95,109),(1,93,79)]:
        r, ref = by[q,idx], by[q,n]
        check(r['label'].endswith('+0.0000/R/restore') and
              ref['label'] == r['label'].replace('/R/','/N/'), 'restore pair')
        restore.append(bounds(r,gains[q,idx],ref['vis_3']))
    rr = list(map(fmean,zip(*restore)))
    tail = [bounds(by[0,i],(s.VIS1_REF,s.IR1_REF),by[0,i]['vis_3']) for i in range(104,108)]
    rt = list(map(fmean,zip(*tail)))
    check(rr[1] < -.010 and rt[0] > .010, 'monotone failure witnesses')
    print('Historical monotonicity bounds: M2 R restore',rr,'raw tail',rt)
    e = j['evaluation_summary']
    result = ev.evaluate_s1_sensitivity(rows)
    check(canon(result)==canon(e['s1_sensitivity']) and len(result['comparisons'])==20 and result['passed']
          and list(opening)==e['opening_ref'] and list(first)==e['opening_medians'],'S1')
    print('S1 20/20, worst',max(abs(x['rel_diff']) for x in result['comparisons']),
          'crossed censor count',sum(r['ir_3']<=5 or r['vis_3']<=2 for r in lit))
    group = t.ev.groups(lit)
    for name,m in e['methods'].items():
        failures = []
        cells = m['cells']
        check(len(cells)==28 and len(m['roles'])==8 and m['max_abs_individual_residual']<.04
              and m['max_abs_matched_individual']<.04,'reported margins')
        same(max(abs(x['mean']) for x in cells.values()),m['max_abs_cell_bias'])
        same(max(abs(x['last_four_mean']) for x in cells.values()),m['max_abs_tail_bias'])
        for k,c in cells.items():
            if k.endswith('/cell'):
                check(abs(c['mean']) < .01 and abs(c.get('mean_prediction_diff',0)) < .01,'cell')
                if '/R/' in k:
                    same(c['mean'] - cells[k.replace('/R/','/N/')]['mean'],c['mean_prediction_diff'])
            if ('/+0.0000/' in k or k.endswith(('/open','/close'))) and abs(c['last_four_mean'])>=.01:
                failures.append(k+': centered tail')
        for k,r in m['roles'].items():
            same(fmean(r['signed_by_sweep'].values()),r['mean'])
            for direction,diff in r.get('matched_mean_by_sweep',{}).items():
                same(diff,r['signed_by_sweep'][direction] -
                     m['roles'][k.replace('/R/','/N/')]['signed_by_sweep'][direction])
                check(abs(diff)<.01,'role matching')
            if abs(r['mean'])>=.01:
                failures.append(k+': role mean')
        # A- on the linear loss segment. These contrasts need only reported
        # first/mean residuals and raw VIS3, never an inferred curve.
        for K in [1,12]:
            def axis(d,a):
                return f'{d:+d}/{a}/N/cell'
            x,y = '-50.7375','-13.3875'
            def term(d,a,k):
                key=axis(d,a)
                truth=[r['vis_3'] for r in group[key][:k]]
                bound=m['max_abs_individual_residual']*s.SCALE
                check(min(truth)>bound and max(truth)+bound<s.TARGET,'linear range')
                delta=cells[key]['first' if k==1 else 'mean']
                return -k*delta*s.SCALE/(16*s.TARGET), k*(1-fmean(truth)/s.TARGET)/16
            combos=[]
            for pa,pp,sa,sp in product([-1,1],repeat=4):
                terms=term(pa,x,1),term(pp,x,1),term(sa,x,K),term(sp,y,K)
                err,truth=[a-b+c-d for a,b,c,d in zip(*terms)]
                combos.append((sa,sp,err,truth,truth+err))
            a=m['D_lock_A_minus_332'][str(K)]
            for key,w in [('-1',a['shared']['-1']),('+1',a['shared']['+1']),('all',a['unshared'])]:
                subset=[r for r in combos if key=='all' or r[0]==r[1]==int(key)]
                for i,field in enumerate(['error_interval','nominal_loss_interval','loss_interval'],2):
                    vals=[r[i] for r in subset]
                    same([min(vals),max(vals)],w[field])
                same(max(abs(r[2]) for r in subset),w['worst'])
                if key!='all' and w['worst']>=.01:
                    failures.append(f'K={K}/{key}/A-: objective error')
            check(m['D_lock_weighted'][str(K)]['unshared']['worst']<.010,'weighted bound')
        for q,part in enumerate(e['partials']):
            comp=part['methods'][name]
            check(part['passed'] and comp['passed']==(not comp['failures']),'partial')
            failures.extend(f'request {q}: {reason}' for reason in comp['failures'])
        check(sorted(failures)==sorted(m['failures']) and not m['passed'],'failure set')
        print(name,'summary checks:',failures)
    check(e['complete'] and not e['passed'] and e['primary']=='M2_roll16'
          and e['failures']==e['methods']['M2_roll16']['failures'],'primary')

def historical_curves(prior, frame):
    """Numerical witness using ONLY Turn 60. No V3 inputs, no fit to VIS3.
    Reproduce the three lines and flat ends in remote_pilot._ir_knots.
    Adjacent lines meet at measured means on the retained ADC grids.
    Their middle slope equals the endpoint chord slope. The shared vertical
    shift preserves the sum of both inner ordinates. Verify the resulting
    floating point function at every old prediction before using it.
    """
    vals, curves = {}, {}
    for row in prior['rows']:
        r = frame.iloc[row['index']].to_dict()
        k = (t.bridge_eval._branch(r),r['ir_3'])
        check(k[0]==row['branch'] and vals.setdefault(k,row['f'])==row['f'],'witness input')
    check(len(prior['rows'])==172 and len(vals)==95,'historical inputs')
    for b in ['pos','neg']:
        def line(i,j):
            m=(vals[b,j]-vals[b,i])/(j-i)
            return m,vals[b,i]-m*i
        a,c=line(8,277)
        m,d=line(422,431)
        n,f=line(643,688)
        y1=vals[b,7]
        x1=(y1-c)/a
        xs=(x1,(d-c)/(a-m),(f-d)/(m-n),(f-y1+m*x1)/(m-n))
        x1,x2,x3,x4=[round(x*r)/r for x,r in zip(xs,[4,6,6,10])]
        y4=round((n*x4+f)*10)/10
        mid_sum=round((m*(x2+x3)+2*d)*6)/6
        b2,b3=[(y4-y1)/(x4-x1)*(x-x1)+y1 for x in (x2,x3)]
        shift=(mid_sum-b2-b3)/2
        lo,hi=s.SUPPORT[b]
        cx=[lo,x1,x2,x3,x4,hi]
        cy=[y1,y1,b2+shift,b3+shift,y4,y4]
        curves[b]=t.bridge_eval._curve(b,dict(ir_3=cx,nominal_vis_3=cy,ir_support=[lo,hi],
                                              monotone=True,extrapolate=False))
        check(all(t.bridge_eval._interpolate(x,cx,cy)==v for (branch,x),v in vals.items()
                  if branch==b),'historical function differs')
    print('Numerical witness matches all 95 historical inputs. Original calibration file not authenticated here.')
    return curves

def full_report(knots, rows, j):
    report=ev.evaluate_v3_l1_day(-1,rows,knots)
    pin=j['custody_manifest_file_sha256s']['v3_evaluation.json']
    check(digest(report)==pin and len(canon(report))==1612477,'full evaluation digest')
    e=j['evaluation_summary']
    for k,value in e.items():
        if k not in ('methods','partials'):
            check(canon(report[k])==canon(value),'report '+k)
    for name,wanted in e['methods'].items():
        actual=report['methods'][name]
        for field,value in wanted.items():
            if field=='D_lock_A_minus_332':
                for k,entry in value.items():
                    for key,v in entry.items():
                        check(canon(actual['D_lock'][k]['states']['A-']['332'][key])==canon(v),'A-')
            elif field=='D_lock_weighted':
                for k,v in value.items():
                    check(canon(actual['D_lock'][k]['weighted'])==canon(v),'weighted')
            else:
                check(canon(actual[field])==canon(value),name+' '+field)
    for a,w in zip(report['partials'],e['partials'],strict=True):
        for k,v in w.items():
            if k=='methods':
                for name,obj in v.items():
                    check(all(canon(a[k][name][key])==canon(val) for key,val in obj.items()),'partial field')
            elif k=='s1_passed':
                check(a['s1_sensitivity']['passed']==v,'partial S1')
            else:
                check(canon(a[k])==canon(v),'partial '+k)
    print('FULL NUMERICAL EVALUATION MATCH', pin)
    diagnostics(rows,report,knots)
    return report

def diagnostics(rows, report, curves):
    """Prespecified results above. All quantities here are descriptive only."""
    from statistics import correlation
    lit=rows[4:]
    m=report['methods']
    by={(r['request'],r['index']):i for i,r in enumerate(lit)}
    vis,ir=report['opening_medians']
    ws=ev.M2WindowState()
    gains=[]
    for row in lit:
        ws=ws.push(row)
        gains.append(ws.medians)
    ratio=[(v/i)/(vis/ir)-1 for v,i in gains]
    print('W16 ratio lag 1',correlation(ratio[15:-1],ratio[16:]))
    for angle in ['-50.7375','-13.3875']:
        idx=[i for i,r in enumerate(lit) if r['label']==f'+1/{angle}/N/cell']
        d=fmean(ratio[i] for i in idx)
        f1=[m['M1_open16']['rows'][i]['f'] for i in idx]
        f2=[m['M2_roll16']['rows'][i]['f'] for i in idx]
        change=fmean(f2)-fmean(f1)
        visible=fmean(f*(gains[i][0]/vis-1) for f,i in zip(f1,idx,strict=True))
        print(angle, 'ratio vs opening, total change, VIS first, IR second', d,change,visible,change-visible)
    center=[i for i,r in enumerate(lit) if abs(r['pol_1'])<3 and r['pol_2']==0]
    flat=curves['neg'].ir_3[-2]
    print('Central rows',len(center),'flat upper segment starts at',flat)
    for name in m:
        denoms={'M2_roll16':[p[1] for p in gains],'M1_open16':[ir]*len(lit),
                'raw_v1':[s.IR1_REF]*len(lit)}[name]
        print(name,'on plateau',sum(lit[i]['ir_3']*s.IR1_REF/denoms[i]>=flat for i in center))
    for q,a in [(0,95),(0,109),(1,79),(1,93)]:
        i=by[q,a]
        row=lit[i]
        ds=[row[k]-fmean(r[k] for r in lit[i-13:i-1]) for k in ['vis_3','ir_3']]
        print(q,a,'raw VIS/IR vs pre-cell',ds,'M2 paired V',m['M2_roll16']['rows'][i]['V'])
    for q in [0,1]:
        print(q,'VIS3 opening / closing tails',
              [fmean([r['vis_3'] for r in lit if r['label']==label and r['request']==q][-4:])
               for label in ['open','close']])
    groups=t.ev.groups(lit)
    def deviations(k):
        return [r[k]-fmean(x[k] for x in cell) for tag,cell in groups.items()
                if tag.endswith('/cell') for r in cell]
    for x,y in [('vis_1','ir_1'),('vis_1','vis_2'),('ir_1','ir_2')]:
        print(x,y,'within-cell correlation',correlation(deviations(x),deviations(y)))
    for a in ['-50.7375','-37.3500','-13.3875','+0.0000','+13.3875','+37.3500','+50.7375']:
        diff=[fmean(r[k] for r in groups[f'+1/{a}/N/cell'])-fmean(r[k] for r in groups[f'-1/{a}/N/cell'])
              for k in ['vis_3','ir_3','angle_1','angle_1_digital']]
        print(a,'second minus first, nominal VIS3 / IR3 / angle 1 / digital 1',diff)


def main():
    global t,ev,s,canon,digest
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=HERE.parent.parent,help='Hegel Machine directory')
    cli.add_argument('--evidence',type=Path,required=True,help='272 bundle and both unmodified CSVs')
    cli.add_argument('--archive',type=Path,default=HERE/'TRACKB_TURN64_V3_L1_ARCHIVE.json')
    cli.add_argument('--history',type=Path,help='Turn 60 originals, b2_r2_verification_bundle.json and raw_sdk_response_req0.csv')
    cli.add_argument('--draw',type=Path,help='Original 261')
    cli.add_argument('--proposal',type=Path,help='Original inactive 266')
    cli.add_argument('--calibration',type=Path,help='Original private pilot_calibration.json')
    cli.add_argument('--sealed-campaign',type=Path,help='Original private v3_l1 root, requires full operator stack')
    args=cli.parse_args()
    arc=json.loads(get(args.archive,'c5d0a87070e3c76d42bacb29482eb3bc9e1e242cfa9734f3a4f9c2970294d9e9'))
    j=json.loads(get(args.evidence/'272_v3_l1_verification_bundle.json',BUNDLE))
    g,z=j['v3_grant_copy'],j['timing_and_settlement']
    root=args.root.resolve()
    for name,pin in {**g['v3_code_sha256'],**arc['other_code_sha256']}.items():
        get(root/name,pin)
    sys.path.insert(0,str(root/'src'))
    from hegel_machine.track_b_v3 import transport as t
    s,ev,canon,digest=t.s,t.ev,t.canonical,t.digest
    check(t.ROOT==root and t.compute_v3_code_hashes()==g['v3_code_sha256'],'wrong root')
    old=t.verify_v3_lineage()
    check(arc['approved_transport_commit']==g['approved_transport_commit']==j['approved_transport_commit']==REV
          and arc['campaign_file_sha256']==j['campaign_file_sha256'] and arc['classification']==LABEL
          and arc['authorized'] is False and arc['permitted_gross']==0 and arc['last_recorded_wallet']==256
          and arc['receipt_sha256']==j['transition_1']['state']['receipt_sha256']
          and arc['postflight_transaction_ids_sha256']==j['v3_billing_reconciliation']['postflight_transaction_ids_sha256']
          and arc['summary_sha256']==digest(j['evaluation_summary']),'archive')
    for name,pin in arc['inputs_sha256'].items():
        if name.startswith('271_') and (args.evidence/name).is_file():
            get(args.evidence/name,pin)
            print('Dossier bytes match')
    obs=json.dumps(j['external_slot_observation'],indent=2,sort_keys=True)+'\n'
    check(sha(obs.encode())==arc['earlier_records_sha256']['269'],'slot observation')
    check(g['randomization_commitment']['opening_direction']==-1 and
          digest([s.v3_l1_plan(-1)])==g['plans_sha256'],'draw and plan')
    with localcontext(t.b1._BRIDGE_CONTEXT):
        look,curves=verify_history(args,arc,old,g)
        intent,final=authority(j,g,z)
        plan=s.v3_l1_plan(-1)
        rows,payloads,opening=acquisition(args,j,g,z,plan)
        custody(j,g,z,plan,payloads,intent,final)
        science(j,rows,opening,look)
        if curves:
            full_report(curves,rows,j)
        if args.calibration:
            full_report(t.bridge_eval.load_knots(args.calibration),rows,j)
            print('Original calibration digest checked')
        if args.sealed_campaign:
            path=args.sealed_campaign.absolute()
            for file,pin in j['campaign_file_sha256'].items():
                get(path/file,pin)
            check(t.verify_v3_sealed_bundle(path/g['output_dir'],path)==j['v3_public'],'private seal')
            print('Operator private campaign verified')
        else:
            print('Private campaign not supplied. No independent check of transaction pages or clock anchors.')
        if not (args.history or args.calibration or args.sealed_campaign):
            print('Summary and interval mode. Full evaluation not regenerated.')
    print('FORENSIC CHECK PASSED |',LABEL,'| HOLD 0')

if __name__=='__main__':
    main()
