import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_llama256_g as run
from protocol import TASKS, atomic_json, seed_for


class PairedTest(unittest.TestCase):
    def test_full_pairs(self):
        def seeds(shards):
            return [seed_for(i, j) for s in range(shards) for i in range(s,553,shards)
                    for j in range(4)]
        for n in (16,48):
            self.assertEqual(sorted(seeds(n)),list(range(42,42+2212)))

    def test_no_fake_baseline_rate_and_correct_denominator(self):
        stats = run.summarize([],256)
        stats.update(run.guard_statistics([],run.MARGIN))
        rec = dict(final_image_mean_entropy=5,statistics=stats)
        self.assertIsNone(run.experiment_d_metrics([rec],image_tokens=run.TOKENS)['acceptance_rate_percent'])
        stats.update(checks=5,adopted_candidates=2,kept_original=3,changed_windows=2,covered_tokens=30)
        result = run.experiment_d_metrics([rec],image_tokens=run.TOKENS)
        self.assertEqual(result['trigger_position_fraction'],5/256)
        self.assertEqual(result['window_coverage_fraction'],30/256)
        self.assertEqual(result['acceptance_rate_percent'],40)

    def test_compares_only_matching_complete_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for m,score in ((run.NATIVE,.5),(run.G,.51)):
                r=dict(method=m,overall=score,task_scores={k:score for k in TASKS},common={},
                       prompts=553,images=2212,formal_complete_benchmark=True)
                p=d/f'{m}.metrics.json'
                atomic_json(p,r)
                run.compare(d)
                if m==run.NATIVE:
                    self.assertFalse((d/'comparison.json').exists())
            self.assertAlmostEqual(run.info(d/'comparison.json')['delta_percentage_points'],1)
            for bad in (dict(images=100),dict(common={'seed':7})):
                atomic_json(p,{**r,**bad})
                with self.assertRaises(ValueError):
                    run.compare(d)

    def test_g_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for name in ('setup_complete.json','asset_manifest.json','environment.freeze.txt'):
                atomic_json(d/name,{})
            atomic_json(d/'setup_complete.json',dict(source_revision=run.REV,torch='torch',transformers='hf'))
            a=SimpleNamespace(clean=d,shards=48,method=run.G)
            policy=run.shared(a)['policy']
            self.assertEqual(policy['config']['shift_quantile'],.91)
            self.assertEqual(policy['min_gain'],.12140592300530617)
            self.assertEqual(policy['controller'],'search_mean_guard')
            a.method=run.NATIVE
            self.assertIsNone(run.shared(a)['policy'])

    def test_stage1_identity_and_digest(self):
        import hashlib
        self.assertEqual((run.RESOLUTION,run.GRID,run.TOKENS),(256,16,256))
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            a=SimpleNamespace(clean=d/'llamagen512_clean_20261217')
            path=run.checkpoint(a)
            self.assertEqual(path,d/'llamagen_repro_20261117/models/t2i_XL_stage1_256.pt')
            path.parent.mkdir(parents=True)
            path.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                run.verify_checkpoint(path)
            with patch.object(run,'EXPECTED_SHA',hashlib.sha256(b'bad').hexdigest()):
                self.assertEqual(run.verify_checkpoint(path),run.stamp(path))

    def test_sampler_observer_restores_on_failure(self):
        import sys
        original=object()
        def fail(*args,**kw):
            self.assertIsNot(upstream.sample,original)
            raise ValueError('stop')
        upstream=SimpleNamespace(sample=original,generate=fail)
        with patch.dict(sys.modules,{'torch':object(),'autoregressive.models.generate':upstream}):
            with self.assertRaisesRegex(ValueError,'stop'):
                run.native_sample(None,None,None)
        self.assertIs(upstream.sample,original)


if __name__=='__main__':
    unittest.main()
