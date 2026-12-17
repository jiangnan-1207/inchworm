"""Full GenEval: original four policies, Experiment D, or experiments E/F/G."""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from inchworm_core import Config
from merge_full import merge
from protocol import (PROMPT_SHA256, TASKS, atomic_json, bind_run, completed, commit_image,
                      load_prompts, paths, seed_for, sha, validate_outputs)
from window_full_policies import METHODS, EXPERIMENT_D, generate, summarize
import efg

SOURCE = Path(__file__).resolve().parent
SOURCES = ('window_full_policies.py', 'run_window_full_geneval.py', 'run_window_retry.py',
           'janus_backend.py', 'inchworm_core.py', 'protocol.py', 'merge_full.py',
           'evaluate_benchmark.py', 'short_worker_tmp.py')


def shared_spec(args, method=None):
    spec = {'scope': 'full_shard', 'model': 'Janus-Pro-1B', 'shards': args.shards,
            'prompt_sha256': PROMPT_SHA256, 'samples_per_prompt': 4,
            'seed_rule': '42 + 4*original_prompt_id + sample_id',
            'branch_seed_rule': 'seed + 2**63; independent from main stream for all policies',
            'config': asdict(Config()), 'image_tokens': 576, 'resolution': 384,
            'cfg': 5.0, 'temperature': 1.0, 'dtype': 'bf16', 'tf32': False,
            'policies': {
                'backbone': 'observe triggers only; keep original',
                'retry_guard': 'retry entire window once; adopt iff mean strictly lower; ties keep original',
                'search_mean': 'top4 H sites, top2 nonoriginal tokens/site; min whole-window mean, no guard',
                'search_lookahead': 'same candidates; top2 by mean then 0.5 mean + 0.5 lookahead, no guard; terminal mean only'},
            'asset_revisions': json.loads((args.root/'benchmarks/setup_records/model_revisions_v1.json').read_text()),
            'source_sha256': {n: sha(SOURCE/n) for n in SOURCES}}
    if args.experiment_d:
        spec['policies'] = {EXPERIMENT_D: 'top4 H sites, top2 nonoriginal tokens/site; '
            'adopt minimum whole-window mean only if strictly below original; no lookahead'}
    if getattr(args, 'efg', False):
        spec['source_sha256']['efg.py'] = sha(SOURCE/'efg.py')
        if method is not None:
            params = args.plan['settings'][method]
            spec['config']['shift_quantile'] = params['shift_quantile']
            spec['min_gain'] = params['min_gain']
            spec['policies'] = args.plan['settings']
            spec['controller'] = EXPERIMENT_D
            spec['plan_sha256'] = args.plan_hash
    return spec


def task_mapping(task, shards, methods=METHODS):
    if not 1 <= shards <= 553 or not 0 <= task < len(methods)*shards:
        raise ValueError('Invalid task/shard count')
    method, shard = methods[task // shards], task % shards
    return method, shard, list(range(shard, 553, shards))


def generate_shard(args, rows):
    import numpy as np
    from PIL import Image
    import torch
    from janus_backend import JanusBackend
    from run_window_retry import load_janus, prepare_prompt

    method, shard, ids = task_mapping(args.task_index, args.shards, args.methods)
    spec = {**shared_spec(args, method), 'method': method, 'shard_index': shard, 'prompt_ids': ids}
    controller = spec.get('controller', method)
    config = Config(**spec['config'])
    gain = spec.get('min_gain', 0.0)
    out = args.run/'shards'/f'{method}_{shard}'
    bind_run(out, spec)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = None
    for i in ids:
        initial = None
        for j in range(4):
            trace = out/method/f'{i:05d}'/'traces'/f'{j:04d}.json.gz'
            image_path, receipt = paths(out, method, i, j)
            if completed(image_path, receipt, spec, rows[i]):
                record = json.loads(receipt.read_text())
                if sha(trace) != record['trace_sha256']:
                    raise ValueError('Existing trace checksum mismatch')
                continue
            if model is None:
                model, processor = load_janus(args.data_root)
            if initial is None:
                initial = prepare_prompt(model, processor, rows[i]['prompt'])
            seed = seed_for(i, j)
            backend = JanusBackend(model)
            main_rng = torch.Generator(device=backend.device).manual_seed(seed)
            branch_rng = torch.Generator(device=backend.device).manual_seed(seed + 2**63)

            def draw(p, rng):
                return int(torch.multinomial(p.probabilities, 1, generator=rng).item())

            with torch.inference_mode():
                tokens, entropies, events = generate(backend, initial, 576, controller,
                    lambda p: draw(p, main_rng), lambda p: draw(p, branch_rng), config, min_gain=gain)
                decoded = model.gen_vision_model.decode_code(
                    torch.tensor([tokens], device=backend.device, dtype=torch.int), shape=[1, 8, 24, 24])
                pixels = decoded.float().cpu().numpy().transpose(0, 2, 3, 1)[0]
                image = Image.fromarray(np.clip((pixels+1)*127.5, 0, 255).astype(np.uint8))
            trace.parent.mkdir(parents=True, exist_ok=True)
            temp = trace.with_name(trace.name+'.part')
            with gzip.open(temp, 'wt', encoding='utf-8') as f:
                json.dump({'tokens': tokens, 'entropies': entropies, 'checks': events}, f, allow_nan=False)
            temp.replace(trace)
            stats = summarize(events, 576)
            if controller == EXPERIMENT_D:
                stats.update(guard_statistics(events, gain))
            commit_image(out, method, i, j, rows[i], spec, image, {
                'method': method, 'seed': seed, 'trace_sha256': sha(trace),
                'final_image_mean_entropy': mean(entropies), 'statistics': stats,
                'torch': torch.__version__, 'gpu': torch.cuda.get_device_name()})
            print('FULL_POLICY_IMAGE_OK', method, i, j, 'checks', len(events), flush=True)
    count = validate_outputs(out, method, rows, ids, 4)
    atomic_json(out/'completed.json', {'status': 'completed', 'images': count, 'method': method})


def guard_statistics(events, min_gain=0.0):
    """Validate decisions before committing an image, including rejected windows."""
    total = 0.0
    ties = 0
    for e in events:
        candidates = e['candidates']
        if len(candidates) != 2 * min(4, e['window_length']):
            raise ValueError('Unexpected Experiment D proposal count')
        best = min(candidates, key=lambda c: (c['mean_entropy'], c['id']))
        h = best['mean_entropy']
        original = e['original_mean_entropy']
        take = original - h > min_gain
        if ((e['selected'] == 'candidate') != take
                or e['selected_tokens'] != (best['tokens'] if take else e['original_tokens'])
                or e['selected_mean_entropy'] != (h if take else original)
                or (e['selected_tokens'] != e['original_tokens']) != take):
            raise ValueError('Experiment D guard or token mismatch')
        total += h
        ties += h == original
    return {'best_candidate_entropy_sum': total, 'ties_kept': ties}


def aggregate_statistics(receipts, *, image_tokens=576):
    stats = [r['statistics'] for r in receipts]
    checks = sum(s['checks'] for s in stats)
    retry_count = sum(s['retry_windows'] for s in stats)
    return {'mean_final_image_entropy': mean(r['final_image_mean_entropy'] for r in receipts),
        'total_checks': checks, 'mean_checks_per_image': checks/len(receipts),
        'trigger_position_fraction': checks/(len(receipts)*image_tokens),
        'window_coverage_fraction': sum(s['covered_tokens'] for s in stats)/(len(receipts)*image_tokens),
        'adopted_candidates': sum(s['adopted_candidates'] for s in stats),
        'kept_original': sum(s['kept_original'] for s in stats),
        'changed_windows': sum(s['changed_windows'] for s in stats),
        'original_window_mean_entropy': sum(s['original_window_entropy_sum'] for s in stats)/checks if checks else None,
        'selected_window_mean_entropy': sum(s['selected_window_entropy_sum'] for s in stats)/checks if checks else None,
        'retry_window_mean_entropy': sum(s['retry_window_entropy_sum'] for s in stats)/retry_count if retry_count else None}


def experiment_d_metrics(receipts, *, image_tokens=576):
    metrics = aggregate_statistics(receipts, image_tokens=image_tokens)
    checks = metrics['total_checks']
    edits = metrics['changed_windows']
    if edits != metrics['adopted_candidates'] or edits + metrics['kept_original'] != checks:
        raise ValueError('Inconsistent acceptance totals')
    best_sum = sum(r['statistics']['best_candidate_entropy_sum'] for r in receipts)
    del metrics['retry_window_mean_entropy']  # No whole-window retry in D.
    return {**metrics, 'mean_edits_per_image': edits/len(receipts),
            'acceptance_rate_percent': 100*edits/checks if checks else None,
            'ties_kept': sum(r['statistics']['ties_kept'] for r in receipts),
            'best_candidate_window_mean_entropy': best_sum/checks if checks else None}


def score_full(args, rows):
    out = args.run/'merged'
    for method in args.methods:
        expected = shared_spec(args, method)
        merge(args.root, args.run, method, args.shards, out)
        spec = json.loads((out/f'{method}.coverage.json').read_text())['specification']
        if spec != {**expected, 'method': method}:
            raise ValueError('Unexpected source/config in generated images')
    cmd = ['--root', str(args.root), '--scratch', str(args.data_root), '--out', str(out),
           '--scope', 'full', '--stage']
    subprocess.run([sys.executable, str(SOURCE/'evaluate_benchmark.py'), *cmd, 'preflight'], check=True)
    import evaluate_benchmark
    evaluate_benchmark.METHODS = list(args.methods)
    sys.argv = [sys.argv[0], *cmd, 'evaluate']
    evaluate_benchmark.main()
    results = {}
    for method in args.methods:
        summary = json.loads((out/'evaluation'/f'{method}.summary.json').read_text())
        if not summary['formal_complete_benchmark'] or summary['images'] != 2212 or summary['prompts'] != 553:
            raise ValueError('Incomplete benchmark summary')
        receipts = []
        for i in range(553):
            for j in range(4):
                r = json.loads(paths(out, method, i, j)[1].read_text())
                if r['seed'] != seed_for(i, j) or r['method'] != method:
                    raise ValueError('Wrong seed/method')
                if r['trace_sha256'] != sha(out/method/f'{i:05d}'/'traces'/f'{j:04d}.json.gz'):
                    raise ValueError('Damaged trace')
                receipts.append(r)
        if method == EXPERIMENT_D:
            report = {**summary, 'model': expected['model'], 'method': method,
                      'geneval_percent': 100*summary['overall'],
                      **experiment_d_metrics(receipts)}
            atomic_json(out/'evaluation/experiment_d.json', report)
            print('EXPERIMENT_D_FULL_GENEVAL_OK', json.dumps(report), flush=True)
            return
        if method in efg.EFG:
            results[method] = {**summary, **experiment_d_metrics(receipts),
                               **args.plan['settings'][method], 'method': method,
                               'model': expected['model'], 'geneval_percent': 100*summary['overall']}
            atomic_json(out/'evaluation'/f'{method}.metrics.json', results[method])
            continue
        results[method] = {**summary, **aggregate_statistics(receipts)}
    if args.efg:
        efg.compare(out/'evaluation', args.plan, results)
        return
    comparison = {'scope': 'full', 'formal_complete_benchmark': True,
        'prompts': 553, 'images_per_strategy': 2212, 'total_images': 8848,
        'results': results,
        'delta_percentage_points_vs_backbone': {m: 100*(results[m]['overall']-results['backbone']['overall']) for m in METHODS[1:]},
        'lookahead_minus_mean_percentage_points': 100*(results['search_lookahead']['overall']-results['search_mean']['overall']),
        'notice': 'Each policy continues its own selected context; windows are not paired after divergence. No image-quality guarantee from entropy alone.'}
    atomic_json(out/'evaluation/four_policy_comparison.json', comparison)
    print('FOUR_POLICY_FULL_GENEVAL_OK', json.dumps(comparison), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('generate', 'score', 'calibrate', 'verify'))
    for name in ('root', 'data-root', 'run'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--shards', type=int, default=32)
    p.add_argument('--task-index', type=int, default=0)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--experiment-d', action='store_true', help='Run search_mean_guard alone')
    modes.add_argument('--efg', action='store_true', help='Run the three matched EFG policies')
    p.add_argument('--prior-four', type=Path)
    p.add_argument('--prior-d', type=Path)
    args = p.parse_args()
    args.methods = (EXPERIMENT_D,) if args.experiment_d else METHODS
    rows = load_prompts(args.root/'benchmarks/geneval/prompts/evaluation_metadata.jsonl')
    if args.phase in ('calibrate', 'verify'):
        if not args.efg or not args.prior_d or not args.prior_four:
            p.error('Calibration requires --efg --prior-d DIR --prior-four DIR')
        efg.prepare(args.run, args.prior_four, args.prior_d, shared_spec(args), args.phase == 'verify')
        return
    if args.efg:
        args.methods = efg.EFG
        args.plan = efg.load_plan(args.run, shared_spec(args))
        args.plan_hash = sha(args.run/'efg_plan.json')
    task_mapping(args.task_index, args.shards, args.methods)
    (generate_shard if args.phase == 'generate' else score_full)(args, rows)


if __name__ == '__main__':
    main()
