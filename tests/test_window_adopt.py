import random
import unittest
from dataclasses import dataclass
from unittest.mock import patch
from inchworm_core import Config
from window_adopt import generate
from window_retry import generate as retry_generate
from evaluate_window_subset import validate_subset_ids, task_scores_from_records
from protocol import TASKS


@dataclass
class Prediction:
    prefix: tuple
    entropy: float


class Backend:
    def predict(self, prefix):
        return Prediction(prefix, 1 + len(prefix) % 5 + sum(prefix) / 10)

    def append(self, p, z):
        return (*p.prefix, int(z))

    def alternatives(self, p, original, k):
        return [z for z in (1, 2, 3) if z != original][:k]


class AdoptTests(unittest.TestCase):
    def test_backbone_matches_plain_sampling_without_any_branches(self):
        rng = random.Random(42)
        zs, hs, events = generate(Backend(), (), 30, 'backbone',
            lambda p: rng.randrange(4), lambda p: self.fail('Unexpected branch'))
        rng = random.Random(42)
        expected = [rng.randrange(4) for _ in range(30)]
        self.assertEqual(zs, expected)
        self.assertEqual(hs, [Backend().predict(tuple(zs[:i])).entropy for i in range(30)])
        self.assertEqual(events, [])

    def test_retry_matches_existing_always_adopt_controller(self):
        def run(legacy):
            main_rng, branch_rng = random.Random(42), random.Random(123)
            main = lambda p: main_rng.randrange(4)
            branch = lambda p: branch_rng.randrange(4)
            cfg = Config(warmup=2, max_window=4)
            if legacy:
                events = []
                zs, hs = retry_generate(Backend(), (), 40, main, branch,
                    keep_lower_entropy=False, on_check=events.append, config=cfg)
                return zs, hs, len(events)
            zs, hs, events = generate(Backend(), (), 40, 'retry_always', main, branch, cfg)
            return zs, hs, len(events)
        self.assertEqual(run(False), run(True))
        self.assertGreater(run(False)[2], 0)

    def test_search_adopts_minimum_and_subsequent_main_prefix_uses_it(self):
        prefixes = []
        def draw(p):
            prefixes.append(p.prefix)
            return 0
        with patch('window_adopt.trigger', side_effect=lambda hs, s, cfg: (len(hs)-s == 6, {})):
            zs, hs, events = generate(Backend(), (), 14, 'search_mean', draw, lambda p: 3,
                                      Config(warmup=2, max_window=6))
        self.assertEqual(len(events), 2)
        for e in events:
            self.assertEqual(len(e['candidates']), 8)
            winner = min(e['candidates'], key=lambda c: (c['mean_entropy'], c['id']))
            self.assertEqual(e['selected_id'], winner['id'])
            self.assertEqual(zs[e['slow']:e['fast']], e['selected_tokens'])
            self.assertAlmostEqual(sum(hs[e['slow']:e['fast']])/6, winner['mean_entropy'])
        self.assertEqual(prefixes[8], tuple(zs[:8]))
        self.assertNotEqual(prefixes[8], tuple([0]*8))

    def test_ties_still_adopt_no_original_guard_or_lookahead(self):
        with patch('window_adopt.trigger', return_value=(True, {})):
            zs, hs, events = generate(Backend(), (), 4, 'search_mean', lambda p: 0,
                                      lambda p: self.fail('No suffix in length-one window'),
                                      Config(warmup=1, max_window=1))
        self.assertEqual(zs, [0, 1, 1, 1])
        for e in events:
            self.assertEqual(e['original_mean_entropy'], e['selected_mean_entropy'])
            self.assertEqual(e['selected_id'], 0)

    def test_subset_validation_and_macro_average(self):
        rows = [{'tag': TASKS[i % 6]} for i in range(553)]
        self.assertEqual(validate_subset_ids(list(range(100)), rows), list(range(100)))
        for ids in ([0]*100, list(range(99)), list(range(99))+[554]):
            with self.assertRaises(ValueError):
                validate_subset_ids(ids, rows)
        records = [{'tag': TASKS[0], 'correct': True}]*95
        records += [{'tag': t, 'correct': False} for t in TASKS[1:]]
        scores, overall = task_scores_from_records(records)
        self.assertEqual(overall, 1/6)
        self.assertEqual(scores[TASKS[0]], 1)
        with self.assertRaises(ValueError):
            task_scores_from_records(records[:95])


if __name__ == '__main__':
    unittest.main()
