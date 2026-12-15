from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import csv
import gzip
import json
import shutil
import subprocess
import tempfile
import unittest
import os

import efg
from inchworm_core import Config, trigger
from protocol import TASKS, atomic_json, seed_for, sha
from run_window_full_geneval import guard_statistics, shared_spec, task_mapping, score_full
from window_full_policies import EXPERIMENT_D, METHODS, generate


class Controlled:
    def predict(self, state):
        return SimpleNamespace(prefix=state, entropy=2. if 1 in state else 3.)

    def append(self, prediction, token):
        return (*prediction.prefix, token)

    def alternatives(self, p, orig, n):
        return [1, 2]


def full(score):
    return dict(formal_complete_benchmark=True, prompts=553, images=2212, overall=score,
                task_scores=dict.fromkeys(TASKS, score), total_checks=4424, changed_windows=2212,
                original_window_mean_entropy=5., selected_window_mean_entropy=4.9,
                mean_final_image_entropy=4.5)


class EFGTests(unittest.TestCase):
    def test_strict_margin_and_rejected_cache(self):
        # Window of length 2. Best candidate has a 0.5 nat gain.
        candidates = []
        for delta, use in [(0, True), (.49, True), (.5, False), (.51, False)]:
            with patch('window_full_policies.trigger', side_effect=lambda h,s,c: (len(h)==3, {})):
                z, h, checks = generate(Controlled(), (), 4, EXPERIMENT_D, lambda p:0,
                                        lambda p:0, Config(warmup=1), min_gain=delta)
            guard_statistics(checks, delta)
            candidates.append(checks[0]['candidates'])
            self.assertEqual(checks[0]['selected']=='candidate', use)
            self.assertEqual(z[1], int(use))
            self.assertEqual(h[-1], 2. if use else 3.)
        self.assertTrue(all(x == candidates[0] for x in candidates))

    def test_recorded_thresholds_match_core(self):
        h = [1.]*15+[2., 1.25]
        fired, diagnostics = trigger(h, 16, Config())
        self.assertTrue(fired)
        trace = dict(entropies=h+[1.]*559, checks=[dict(slow=16, fast=17,
                     trigger=diagnostics, original_mean_entropy=1.25, selected='original',
                     candidates=[dict(mean_entropy=1.25)])])
        counts = dict.fromkeys(efg.GRID, 0)
        gains = []
        efg.scan(trace, gains, counts)
        self.assertEqual(gains, [0.])
        self.assertEqual(counts[.95], 0)
        for q in efg.GRID:
            self.assertEqual(counts[q], int(trigger(h, 16, Config(shift_quantile=q))[0]))

    def test_calibration_ties_and_matched_knobs(self):
        gains = [-.1, 0, 0, .1, .1, .1, .2, .3, .4, .5]
        retry = dict(total_checks=8, changed_windows=3)
        counts = dict(zip(efg.GRID, [10,9,8,7,6,5,4]))
        plan = efg.choose(gains, counts, retry)
        self.assertEqual(plan['q'], .92)
        self.assertEqual(plan['F_fixed_window_rate_percent'], 40.)
        self.assertAlmostEqual(plan['delta'], .15)
        self.assertEqual(sum(x > plan['delta'] for x in gains), 4)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root/'benchmarks/setup_records/model_revisions_v1.json', {})
            args = SimpleNamespace(root=root, experiment_d=False, efg=True, plan=plan,
                                   plan_hash='fake', shards=32)
            specs = [shared_spec(args, m) for m in efg.EFG]
            self.assertEqual([s['config']['shift_quantile'] for s in specs], [.92,.9,.92])
            self.assertEqual([s['min_gain'] for s in specs], [0., plan['delta'], plan['delta']])
            self.assertTrue(all(s['controller']==EXPERIMENT_D for s in specs))
            plan['source_sha256'] = specs[0]['source_sha256']
            atomic_json(root/'efg_plan.json', plan)
            efg.load_plan(root, specs[0])
            plan['settings']['G_both']['min_gain'] = 0.
            atomic_json(root/'efg_plan.json', plan)
            with self.assertRaises(ValueError):
                efg.load_plan(root, specs[0])

    def test_three_full_sets(self):
        seen = {m:[] for m in efg.EFG}
        for i in range(96):
            m, _, ids = task_mapping(i, 32, efg.EFG)
            seen[m].extend(ids)
        for ids in seen.values():
            self.assertEqual(sorted(ids), list(range(553)))
        with self.assertRaises(ValueError):
            task_mapping(96, 32, efg.EFG)

    def test_report_and_full_set_guard(self):
        plan = dict(previous={m: full(.7) for m in (*METHODS, EXPERIMENT_D)},
                    settings=efg.settings(.93, .1))
        new = {m: full(s) for m,s in zip(efg.EFG, [.72,.73,.77])}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            with patch('builtins.print'):
                efg.compare(p, plan, new)
            r = efg.read(p/'efg_comparison.json')
            self.assertEqual(r['new_images'], 6636)
            self.assertAlmostEqual(r['effects_percentage_points']['interaction_G-E-F+D'], 2.)
            with (p/'efg_comparison.csv').open(encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertAlmostEqual(float(rows[-1]['pp_vs_retry_guard']), 7.)
            self.assertEqual(float(rows[-1]['edited_checks_pct']), 50.)
            new['G_both']['images'] = 100
            with self.assertRaises(ValueError):
                efg.compare(p, plan, new)

    def test_mock_prior_calibration_and_scoring_chain(self):
        import evaluate_benchmark
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root/'benchmarks/setup_records/model_revisions_v1.json', {})
            args = SimpleNamespace(root=root, run=root/'new', data_root=root/'assets',
                experiment_d=False, efg=True, shards=32, methods=efg.EFG)
            spec = shared_spec(args)
            old, prior = root/'four', root/'D'
            old_results = {m:full(.7) for m in METHODS}
            old_results['retry_guard'].update(total_checks=1800, changed_windows=900)
            atomic_json(old/'merged/evaluation/four_policy_comparison.json', {'results':old_results})
            atomic_json(prior/'merged/evaluation/experiment_d.json', dict(full(.71),
                        method=EXPERIMENT_D, total_checks=2212, changed_windows=2212, ties_kept=0))
            for m in (*METHODS, EXPERIMENT_D):
                p = prior if m==EXPERIMENT_D else old
                atomic_json(p/'merged'/f'{m}.coverage.json', dict(images=2212,
                            specification=dict(spec, method=m)))
            trace = root/'traces/0000.json.gz'
            trace.parent.mkdir()
            for j in range(4):
                h = [1.]*15+[2., 1., 1.25+j/10]
                diag = trigger(h, 16, Config())[1]
                avg = diag['mean_window']
                event = dict(slow=16,fast=18,trigger=diag,original_mean_entropy=avg,
                             candidates=[dict(mean_entropy=avg-.05-j/10)],selected='candidate')
                (trace.parent/f'{j:04d}.json.gz').write_bytes(gzip.compress(
                    json.dumps(dict(entropies=h+[1.]*558, checks=[event])).encode()))
            hashes = [sha(trace.parent/f'{j:04d}.json.gz') for j in range(4)]
            class Receipt:
                parent = root/'records'
                def __init__(self,m,i,j):
                    self.m, self.i, self.j = m,i,j
                def read_text(self, **kwargs):
                    return json.dumps(dict(seed=seed_for(self.i, self.j), method=self.m,
                        trace_sha256=hashes[self.j],final_image_mean_entropy=4.,
                        statistics=dict(checks=2,covered_tokens=10,retry_windows=0,
                            adopted_candidates=1,kept_original=1,changed_windows=1,
                            original_window_entropy_sum=9.,selected_window_entropy_sum=8.,
                            best_candidate_entropy_sum=7.,ties_kept=0)))
            def paths(folder,m,i,j):
                return None, Receipt(m,i,j)
            with patch('efg.paths', paths), patch('builtins.print'):
                efg.prepare(args.run, old, prior, spec)
            args.plan = efg.load_plan(args.run, spec)
            args.plan_hash = sha(args.run/'efg_plan.json')
            self.assertAlmostEqual(args.plan['delta'], .20)
            def merge(_,run,m,shards,out):
                atomic_json(out/f'{m}.coverage.json', dict(specification=dict(shared_spec(args,m), method=m)))
                atomic_json(out/'evaluation'/f'{m}.summary.json', full(.72))
            def trace_hash(p):
                return hashes[int(p.name[:4])] if p.name.endswith('.gz') else sha(p)
            with patch('run_window_full_geneval.paths',paths), patch('run_window_full_geneval.merge',merge), \
                 patch('run_window_full_geneval.sha',trace_hash), patch('subprocess.run'), \
                 patch.object(evaluate_benchmark, 'main'), patch.object(evaluate_benchmark, 'METHODS', []), \
                 patch('sys.argv', ['test']), patch('builtins.print'):
                score_full(args, [])
            r = efg.read(args.run/'merged/evaluation/efg_comparison.json')
            self.assertEqual(len(r['rows']), 8)
            self.assertAlmostEqual(r['effects_percentage_points']['E_trigger_minus_search_mean_guard'], 1.)

    @unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires bash')
    def test_launcher(self):
        subprocess.run(['bash','tests/efg_slurm.sh'], cwd=Path(__file__).resolve().parents[1],
                       check=True, capture_output=True)
