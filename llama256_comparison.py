"""Compare a full Stage-1 retry run with read-only, previously scored runs."""
import json
from pathlib import Path
from statistics import mean

from protocol import PROMPT_SHA256, TASKS, atomic_json

METHOD = 'llama256_retry_guard'
PRIOR = {256: 'llama256_pair_results_20261218', 512: 'llama512_pair_results_20261217'}
READ_ERRORS = (KeyError, ValueError, TypeError, OSError, AttributeError)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validate(row, name, size):
    c = row['common']
    if (row['method'] != name or row['formal_complete_benchmark'] is not True or
            (row['prompts'], row['images'], c['samples_per_prompt']) != (553, 2212, 4) or
            (c['resolution'], c['image_tokens']) != (size, (size//16)**2) or
            c['prompt_sha256'] != PROMPT_SHA256):
        raise ValueError(f'Unexpected run or coverage for {name}')
    scores = [row['task_scores'][task] for task in TASKS]
    if not all(0 <= v <= 1 for v in scores) or not abs(mean(scores)-row['overall']) < 1e-9:
        raise ValueError(f'Invalid GenEval scores for {name}')


def labels(folder, row):
    result = {}
    with (folder/(row['method']+'.jsonl')).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            key = Path(record['filename']).parts[-3:]
            if key in result or record['correct'] not in (True, False):
                raise ValueError('Duplicate or invalid GenEval label')
            result[key] = (record['tag'], bool(record['correct']))
    if set(result) != {(f'{i:05d}', 'samples', f'{j:04d}.png') for i in range(553) for j in range(4)}:
        raise ValueError('Missing or unexpected image IDs')
    for task in TASKS:
        task_labels = [v for tag,v in result.values() if tag == task]
        if not task_labels or abs(mean(task_labels)-row['task_scores'][task]) > 1e-9:
            raise ValueError('Labels do not match summary')
    return result


def changes(old, new):
    if old.keys() != new.keys() or any(old[k][0] != new[k][0] for k in old):
        raise ValueError('Unmatched prompt categories')
    return dict(incorrect_to_correct=sum(not old[k][1] and new[k][1] for k in old),
                correct_to_incorrect=sum(old[k][1] and not new[k][1] for k in old))


def compare(folder, retry):
    validate(retry, METHOD, 256)
    if retry['policy']['controller'] != 'retry_guard':
        raise ValueError('Expected retry_guard')
    rows, context, deltas, warnings = {}, {}, {}, []
    for size, name in PRIOR.items():
        old = folder.parents[2]/name/'merged'/'evaluation'
        try:
            pair = load(old/'comparison.json')
        except READ_ERRORS as e:
            warnings.append(f'{name}: {e}')
            continue
        for key in ('native','G'):
            method = f'llama{size}_{key}'
            try:
                row = pair[key]
                validate(row,method,size)
                if size == 512:
                    context[method] = row
                    continue
                # The runner changed to add retry. The sampling backend, prompts,
                # model, environment and evaluator must match the original run.
                for field in ('model','seed_rule','cfg','temperature','top_k','top_p','dtype',
                              'tf32','checkpoint_sha256','runtime','base_install_manifest_sha256',
                              'freeze_sha256','evaluator_sha256'):
                    if row['common'][field] != retry['common'][field]:
                        raise ValueError('Different '+field)
                for src in ('llamagen_backend.py','inchworm_core.py','window_full_policies.py',
                            'protocol.py','evaluate_benchmark.py'):
                    if row['common']['sources'][src] != retry['common']['sources'][src]:
                        raise ValueError('Different '+src)
                delta = dict(geneval_pp=100*(retry['overall']-row['overall']),
                             task_pp={t:100*(retry['task_scores'][t]-row['task_scores'][t]) for t in TASKS})
                rows[method], deltas[method] = row, delta
            except READ_ERRORS as e:
                warnings.append(f'Skipped {method}: {e}')
                continue
            try:
                delta['paired_images'] = changes(labels(old,row), labels(folder,retry))
            except READ_ERRORS as e:
                warnings.append(f'No paired labels for {method}: {e}')
    rows[METHOD] = retry
    return dict(stage1_256=rows,retry_minus=deltas,stage2_512_reference_only=context,warnings=warnings)


def write_report(folder, retry):
    atomic_json(folder/'comparison.json',compare(folder,retry))


def show(folder):
    data = folder/(METHOD+'.metrics.json')
    if not data.is_file():
        print('Waiting for complete GenEval metrics. Check the generation and score states above.')
        return
    dest = folder/'comparison.json'
    report = load(dest) if dest.is_file() else compare(folder,load(data))
    for group in ('stage1_256','stage2_512_reference_only'):
        print(group, 'GenEval(%) | checks/image | edits/image | accepted(%) | full entropy')
        for method,r in report[group].items():
            rate = r['acceptance_rate_percent']
            print(method, '%.3f | %.3f | %.3f | %s | %.6f' % (
                100*r['overall'],r['mean_checks_per_image'],r['mean_edits_per_image'],
                'N/A' if rate is None else '%.3f'%rate,r['mean_final_image_entropy']))
    r = report['stage1_256'][METHOD]
    print('Retry GenEval (%)', {t:round(100*v,3) for t,v in r['task_scores'].items()})
    for field in ('prompts','images','total_checks','changed_windows','kept_original','ties_kept',
                  'single_token_windows','original_window_mean_entropy','retry_window_mean_entropy',
                  'selected_window_mean_entropy','mean_final_image_entropy'):
        print(field, r[field])
    for method,delta in report['retry_minus'].items():
        print('Retry minus',method,'%+.3f pp'%delta['geneval_pp'],delta.get('paired_images',''))
    for warning in report['warnings']:
        print('WARNING',warning)
    print(dest if dest.is_file() else data)
