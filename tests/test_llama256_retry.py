import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import llama256_comparison as report
import run_llama256_g as run
from protocol import TASKS, atomic_json, seed_for


class RetryTest(unittest.TestCase):
    def test_exact_coverage(self):
        samples = [seed_for(i,j) for s in range(32) for i in range(s,553,32) for j in range(4)]
        self.assertEqual(sorted(samples),list(range(42,2254)))
        self.assertEqual(run.policy_spec(run.RETRY)['config']['shift_quantile'],.90)
        self.assertEqual(run.policy_spec(run.RETRY)['min_gain'],0)
        self.assertEqual(report.METHOD,run.RETRY)

    def test_one_full_retry_lower_tie_higher_and_continuation(self):
        class Fake:
            def predict(self, state):
                return SimpleNamespace(prefix=state,entropy=state[-1] if state else 1)

            def append(self, p, z):
                return p.prefix + (z,)

        method,cfg,gain = run.settings(run.RETRY)
        draws = iter([1,1,4,4,2])
        with patch('window_full_policies.trigger',side_effect=lambda h,s,c:(len(h) in (18,20,21),{})):
            zs,hs,events = run.generate(Fake(),(),22,method,lambda p:2,lambda p:next(draws),cfg,min_gain=gain)
        self.assertEqual(list(draws),[])
        self.assertEqual(zs[16:],[1,1,2,2,2,2])
        self.assertEqual(hs[16:],[2,1,1,2,2,2])
        self.assertEqual([e['selected'] for e in events],['candidate','original','original'])
        rec = dict(statistics=run.retry_statistics(events),final_image_mean_entropy=3)
        empty = dict(statistics=run.retry_statistics([]),final_image_mean_entropy=4)
        m = run.retry_metrics([rec,empty])
        self.assertEqual(m['mean_checks_per_image'],1.5)
        self.assertEqual(m['mean_edits_per_image'],.5)
        self.assertEqual(m['acceptance_rate_percent'],100/3)
        self.assertEqual(m['mean_final_image_entropy'],3.5)
        self.assertEqual(m['original_window_mean_entropy'],5.5/3)
        self.assertEqual(m['retry_window_mean_entropy'],6/3)
        self.assertEqual(m['selected_window_mean_entropy'],5/3)
        self.assertEqual(m['ties_kept'],1)
        self.assertEqual(m['trigger_position_fraction'],3/512)
        self.assertIsNone(run.retry_metrics([empty])['acceptance_rate_percent'])
        events[2]['selected']='candidate'
        with self.assertRaises(ValueError):
            run.retry_statistics(events)

    def test_prior_comparison_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ('asset_manifest.json','environment.freeze.txt'):
                atomic_json(base/name,{})
            atomic_json(base/'setup_complete.json',dict(source_revision=run.REV,torch='torch',transformers='hf'))
            new = base/'run'/'merged'/'evaluation'
            old = base/report.PRIOR[256]/'merged'/'evaluation'
            spec = run.shared(SimpleNamespace(clean=base,method=run.RETRY,shards=32))
            common = {k:v for k,v in spec.items() if k not in ('method','shards','policy')}
            common['evaluator_sha256'] = 'match'
            def result(method,good):
                score=good/4
                return dict(common=common,method=method,formal_complete_benchmark=True,
                            prompts=553,images=2212,overall=score,task_scores={k:score for k in TASKS},
                            policy=run.policy_spec(method))
            def labels(folder,method,good):
                folder.mkdir(parents=True,exist_ok=True)
                with (folder/(method+'.jsonl')).open('w') as f:
                    for i in range(553):
                        for j in range(4):
                            print(json.dumps(dict(filename=f'{i:05d}/samples/{j:04d}.png',
                                                  tag=TASKS[i%6],correct=j<good)),file=f)
            retry=result(run.RETRY,2)
            labels(new,run.RETRY,2)
            labels(old,run.NATIVE,1)
            labels(old,run.G,3)
            pair=dict(native=result(run.NATIVE,1),G=result(run.G,3))
            atomic_json(old/'comparison.json',pair)
            report.write_report(new,retry)
            deltas=run.info(new/'comparison.json')['retry_minus']
            self.assertEqual(deltas[run.NATIVE]['geneval_pp'],25)
            self.assertEqual(deltas[run.NATIVE]['paired_images']['incorrect_to_correct'],553)
            self.assertEqual(deltas[run.G]['paired_images']['correct_to_incorrect'],553)
            pair['native']['images']=100
            pair['G']['common']={**common,'seed_rule':'wrong'}
            atomic_json(old/'comparison.json',pair)
            self.assertFalse(report.compare(new,retry)['retry_minus'])
