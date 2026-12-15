"""Matched 2x2 Janus ablation. Calibrate once on D's logged decisions, never on scores."""
from bisect import bisect_left, bisect_right, insort
import csv
import gzip
import json
import math

from protocol import TASKS, atomic_json, paths, seed_for, sha
from window_full_policies import EXPERIMENT_D, METHODS

EFG = ('E_trigger', 'F_margin', 'G_both')
GRID = (.90, .91, .92, .925, .93, .94, .95)
N = 553 * 4


def settings(q, delta):
    if q not in GRID[1:] or not (0 < delta < math.inf):
        raise ValueError('Expected a stricter quantile and positive minimum gain')
    return {name: {'shift_quantile': .90 if name == EFG[1] else q,
                   'min_gain': 0.0 if name == EFG[0] else delta}
            for name in EFG}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_full(r):
    if (r['formal_complete_benchmark'] is not True or r['images'] != N or r['prompts'] != 553
            or set(r['task_scores']) != set(TASKS)
            or not all(0 <= x <= 1 for x in r['task_scores'].values())
            or not math.isclose(r['overall'], sum(r['task_scores'].values())/6, abs_tol=1e-10)
            or not 0 <= r['changed_windows'] <= r['total_checks']):
        raise ValueError('Expected full GenEval, six tasks, and consistent edit counts')


def previous(four, d, expected):
    a = four/'merged/evaluation/four_policy_comparison.json'
    b = d/'merged/evaluation/experiment_d.json'
    old = read(a)['results']
    if set(old) != set(METHODS):
        raise ValueError('Expected four original policies')
    old[EXPERIMENT_D] = read(b)
    if old[EXPERIMENT_D]['method'] != EXPERIMENT_D:
        raise ValueError('Expected experiment D')
    for name, result in old.items():
        check_full(result)
        folder = d if name == EXPERIMENT_D else four
        coverage = read(folder/'merged'/f'{name}.coverage.json')
        spec = coverage['specification']
        if coverage['images'] != N or spec['method'] != name:
            raise ValueError(f'Incorrect prior coverage for {name}')
        for k in ('model', 'prompt_sha256', 'samples_per_prompt', 'image_tokens', 'resolution',
                  'cfg', 'temperature', 'dtype', 'tf32', 'seed_rule', 'branch_seed_rule',
                  'asset_revisions', 'config'):
            if spec[k] != expected[k]:
                raise ValueError(f'Prior run {name} differs in {k}')
        for k in ('inchworm_core.py', 'janus_backend.py', 'evaluate_benchmark.py'):
            if spec['source_sha256'][k] != expected['source_sha256'][k]:
                raise ValueError(f'Prior run {name} differs in {k}')
    return old, {p.name: sha(p) for p in (a, b)}


def scan(trace, gains, counts):
    """Recheck triggers at observed boundaries with the actually confirmed prefix."""
    hs = trace['entropies']
    if len(hs) != 576 or not all(map(math.isfinite, hs)):
        raise ValueError('Invalid image entropy trace')
    jumps = []
    end = 16
    for e in trace['checks']:
        s, f, t = e['slow'], e['fast'], e['trigger']
        if not (end <= s < f <= 576 and f-s <= 12 and t['at_max'] == (f-s == 12)):
            raise ValueError('Invalid recorded window')
        end = f
        for i in range(len(jumps), s):
            h = hs[max(0, i-16):i]
            insort(jumps, max(0., hs[i]-sum(h)/len(h)) if h else 0.)
        gain = e['original_mean_entropy'] - min(c['mean_entropy'] for c in e['candidates'])
        if not math.isfinite(gain) or (gain > 0) != (e['selected'] == 'candidate'):
            raise ValueError('D gain disagrees with selection')
        gains.append(gain)
        for q in GRID:
            pos = (s-1)*q
            lo = int(pos)
            threshold = jumps[lo]+(pos-lo)*(jumps[math.ceil(pos)]-jumps[lo])
            a = t['mean_window'] > t['mean_history']
            b = t['max_shift'] > threshold
            passed = (a or b) if t['at_max'] else (a and b)
            if q == .90 and (not passed or not math.isclose(threshold, t['shift_threshold'], abs_tol=1e-9)):
                raise ValueError('D trigger mismatch')
            counts[q] += int(passed)


def choose(gains, counts, retry):
    """Pick q for E on old triggers and delta for F on ALL D gains. G reuses both."""
    target = retry['total_checks']
    rate = retry['changed_windows']/target
    a = sorted(gains)
    if not (0 < rate < 1 and len(a) == counts[.90] and target < len(a)):
        raise ValueError('Unexpected target or number of checks')
    q = min(GRID[1:], key=lambda x: (abs(counts[x]-target), x))
    if counts[q] >= len(a):
        raise ValueError('No reduction on the recorded trigger grid')
    pivot = a[min(len(a)-1, int(len(a)*(1-rate)))]
    # Compare both sides of a tied block under a strict inequality.
    options = {0.}
    for k in (bisect_left(a, pivot), bisect_right(a, pivot)):
        if k:
            options.add(max(0., (a[k-1]+a[k])/2 if k < len(a) else a[-1]))
    def fraction(d):
        return (len(a)-bisect_right(a, d))/len(a)
    delta = min(options, key=lambda d: (abs(fraction(d)-rate), d))
    return {'settings': settings(q, delta), 'q': q, 'delta': delta,
            'target_checks_per_image': target/N, 'target_rate_percent': 100*rate,
            'D_fixed_window_checks_per_image': {str(x): counts[x]/N for x in GRID},
            'F_fixed_window_rate_percent': 100*fraction(delta),
            'notice': 'Exploratory calibration on D traces from the same benchmark. '
                      'Fixed boundaries do not predict new trajectories or scores.'}


def prepare(run, four, d, expected, check_only=False):
    old, fingerprints = previous(four, d, expected)
    merged = d/'merged'
    for i, j in ((0, 0), (552, 3)):
        folder = paths(merged, EXPERIMENT_D, i, j)[1].parent.parent
        if not (folder/'traces'/f'{j:04d}.json.gz').is_file():
            raise FileNotFoundError(f'Missing D traces under {folder}')
    if check_only:
        print('EFG_PRIOR_REPORTS_OK D and four policies, 553 prompts x 4 each')
        return
    gains, counts = [], dict.fromkeys(GRID, 0)
    for i in range(553):
        for j in range(4):
            receipt = paths(merged, EXPERIMENT_D, i, j)[1]
            r = read(receipt)
            path = receipt.parent.parent/'traces'/f'{j:04d}.json.gz'
            if r['method'] != EXPERIMENT_D or r['seed'] != seed_for(i, j) or sha(path) != r['trace_sha256']:
                raise ValueError(f'Wrong D sample or trace hash: {path}')
            with gzip.open(path, 'rt', encoding='utf-8') as h:
                scan(json.load(h), gains, counts)
        if (i+1) % 50 == 0:
            print('D_TRACES_READ', 4*(i+1), flush=True)
    base = old[EXPERIMENT_D]
    if (len(gains) != base['total_checks'] or sum(x > 0 for x in gains) != base['changed_windows']
            or gains.count(0.) != base['ties_kept']):
        raise ValueError('D trace totals differ from experiment_d.json')
    plan = choose(gains, counts, old['retry_guard'])
    print('EFG_PARAMETERS', json.dumps(plan), flush=True)
    plan.update(previous=old, previous_sha256=fingerprints, source_sha256=expected['source_sha256'])
    path = run/'efg_plan.json'
    if path.exists() and read(path) != plan:
        raise ValueError('Refusing to replace different EFG parameters')
    atomic_json(path, plan)


def load_plan(run, expected):
    plan = read(run/'efg_plan.json')
    if (plan['settings'] != settings(plan['q'], plan['delta'])
            or plan['source_sha256'] != expected['source_sha256']):
        raise ValueError('EFG settings or code changed after calibration')
    return plan


def compare(folder, plan, new):
    old = plan['previous']
    results = {**old, **new}
    if set(results) != {*METHODS, EXPERIMENT_D, *EFG}:
        raise ValueError('Expected five previous and three new full runs')
    rows = []
    for m, r in results.items():
        check_full(r)
        checks, edits = r['total_checks'], r['changed_windows']
        knobs = plan['settings'].get(m, {})
        row = {'method': m, 'q': knobs.get('shift_quantile', .90),
               'delta': knobs.get('min_gain', 0 if m in (EXPERIMENT_D, 'retry_guard') else None),
               'checks_per_image': checks/N, 'edits_per_image': edits/N,
               'edited_checks_pct': 100*edits/checks if checks and m != 'backbone' else None,
               'original_window_H': r['original_window_mean_entropy'],
               'selected_window_H': r['selected_window_mean_entropy'],
               'image_H': r['mean_final_image_entropy'], 'GenEval_pct': 100*r['overall']}
        row.update({tag+'_pct': 100*r['task_scores'][tag] for tag in TASKS})
        row.update({'pp_vs_'+ref: 100*(r['overall']-old[ref]['overall']) for ref in old})
        rows.append(row)
    e, f, g = EFG
    scores = {m: 100*r['overall'] for m, r in results.items()}
    effects = {f'{a}_minus_{b}': scores[a]-scores[b] for a,b in
               ((e,EXPERIMENT_D), (f,EXPERIMENT_D), (g,e), (g,f), (g,EXPERIMENT_D))}
    effects['interaction_G-E-F+D'] = scores[g]-scores[e]-scores[f]+scores[EXPERIMENT_D]
    path = folder/'efg_comparison.csv'
    with path.with_suffix('.part').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.part').replace(path)
    atomic_json(folder/'efg_comparison.json', {'formal_complete_benchmark': True, 'prompts': 553,
        'images_per_strategy': N, 'new_images': len(EFG)*N, 'rows': rows,
        'effects_percentage_points': effects, 'results': results,
        'calibration': {k:v for k,v in plan.items() if k != 'previous'}})
    print('EFG_FULL_GENEVAL_OK', json.dumps(rows), flush=True)
