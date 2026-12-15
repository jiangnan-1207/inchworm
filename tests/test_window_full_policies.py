import unittest
from dataclasses import dataclass
from unittest.mock import patch
from inchworm_core import Config, generate as original_generate
from window_retry import generate as retry_generate
from window_full_policies import generate, summarize, METHODS, EXPERIMENT_D
from run_window_full_geneval import (task_mapping, aggregate_statistics, guard_statistics,
                                     experiment_d_metrics)


@dataclass
class Prediction:
    prefix: tuple
    entropy: float


class Backend:
    def __init__(self):
        self.calls = []

    def predict(self, state):
        if isinstance(state, Prediction):
            return state
        self.calls.append(state)
        return Prediction(state, 1 + len(state)%5 + sum(state)/10)

    def append(self, p, token):
        return (*p.prefix, int(token))

    def ready(self, p):
        return p

    def alternatives(self, p, original, k):
        return [z for z in (1, 2, 3) if z != original][:k]

    def sample(self, p):
        return (sum(p.prefix) + len(p.prefix))%4


class PolicyTests(unittest.TestCase):
    def test_d_matches_search_proposals_and_continues_from_the_accepted_state(self):
        class Controlled(Backend):
            def predict(self, state):
                self.calls.append(state)
                h = [1, 8, 7, 6, 5, 1, 1][len(state)]
                if any(state[1:]):
                    h = self.branch_entropy
                return Prediction(state, h)

        receipts = []
        for alt_h, should_accept in ((0.5, True), (10, False)):
            events = {}
            for method in ('search_mean', EXPERIMENT_D):
                b = Controlled()
                b.branch_entropy = alt_h
                with patch('window_full_policies.trigger', side_effect=lambda hs,s,c: (len(hs)==6, {})):
                    zs, hs, checks = generate(b, (), 7, method, lambda p: 0, lambda p: 0,
                                               Config(warmup=1))
                e = events[method] = checks[0]
                self.assertEqual([c['position'] for c in e['candidates']], [2,2,3,3,4,4,5,5])
                self.assertTrue(all(c['lookahead_entropy'] is None for c in e['candidates']))
                self.assertEqual(b.calls[-1], tuple(zs[:6]))
                if method == EXPERIMENT_D:
                    self.assertEqual(e['selected']=='candidate', should_accept)
                    self.assertEqual(zs[1], 1 if should_accept else 0)
                    self.assertEqual(e['selected_mean_entropy'], sum(hs[1:6])/5)
                    receipts.append({'statistics': {**summarize(checks,7), **guard_statistics(checks)},
                                     'final_image_mean_entropy': sum(hs)/7})
            self.assertEqual(events['search_mean']['candidates'],events[EXPERIMENT_D]['candidates'])
        metrics = experiment_d_metrics(receipts)
        self.assertEqual(metrics['mean_edits_per_image'], 0.5)
        self.assertEqual(metrics['acceptance_rate_percent'], 50)
        self.assertGreater(metrics['best_candidate_window_mean_entropy'],metrics['selected_window_mean_entropy'])

    def test_d_single_token_ties_keep_original_and_rate_pools_checks(self):
        receipts = []
        for n in [1,4]:
            b = Backend()
            with patch('window_full_policies.trigger', return_value=(True, {})):
                zs, hs, checks = generate(b, (), n, EXPERIMENT_D, lambda p: 0,
                                           lambda p: self.fail('no suffix'), Config(warmup=1))
            self.assertEqual(zs, [0]*n)
            receipts.append({'statistics': {**summarize(checks,n), **guard_statistics(checks)},
                             'final_image_mean_entropy': sum(hs)/n})
        self.assertIsNone(experiment_d_metrics(receipts[:1])['acceptance_rate_percent'])
        metrics = experiment_d_metrics(receipts)
        self.assertEqual(metrics['mean_checks_per_image'], 1.5)
        self.assertEqual(metrics['ties_kept'], 3)
        self.assertEqual(metrics['acceptance_rate_percent'], 0)

    def test_experiment_d_has_only_one_full_set(self):
        tasks = [task_mapping(i,32,(EXPERIMENT_D,)) for i in range(32)]
        self.assertEqual({m for m,_,_ in tasks}, {EXPERIMENT_D})
        self.assertEqual(sorted(i for _,_,ids in tasks for i in ids), list(range(553)))
        with self.assertRaises(ValueError):
            task_mapping(32,32,(EXPERIMENT_D,))

    def test_pure_backbone_logs_triggers_without_editing_or_extra_forward_calls(self):
        b = Backend()
        zs, hs, events = generate(b, (), 40, 'backbone', b.sample,
                                  lambda p: self.fail('No branches'), Config(warmup=2))
        reference, expected_h = [], []
        plain = Backend()
        for _ in range(40):
            p = plain.predict(tuple(reference))
            reference.append(plain.sample(p))
            expected_h.append(p.entropy)
        self.assertEqual((zs, hs), (reference, expected_h))
        self.assertEqual(len(b.calls), 40)
        self.assertTrue(events)
        self.assertEqual(summarize(events, 40)['adopted_candidates'], 0)

    def test_guard_matches_existing_guard_controller_and_logs_both_means(self):
        cfg = Config(warmup=2, max_window=4)
        legacy_events = []
        b = Backend()
        expected = retry_generate(b, (), 40, b.sample, lambda p: 1,
            keep_lower_entropy=True, on_check=legacy_events.append, config=cfg)
        b = Backend()
        zs, hs, events = generate(b, (), 40, 'retry_guard', b.sample, lambda p: 1, cfg)
        self.assertEqual((zs, hs), expected)
        self.assertEqual(len(events), len(legacy_events))
        for new, old in zip(events, legacy_events):
            self.assertEqual(new['original_mean_entropy'], old['original_mean_entropy'])
            self.assertEqual(new['retry_mean_entropy'], old['retry_mean_entropy'])
            self.assertEqual(new['selected_mean_entropy'], min(new['original_mean_entropy'], new['retry_mean_entropy']))

    def test_lookahead_policy_matches_original_inchworm_controller(self):
        cfg = Config(warmup=2, max_window=4)
        b = Backend()
        expected = original_generate(b, (), 40, cfg)
        b = Backend()
        zs, hs, events = generate(b, (), 40, 'search_lookahead', b.sample, b.sample, cfg)
        self.assertEqual(zs, expected['tokens'])
        self.assertEqual(hs, expected['entropies'])
        old_events = [e for e in expected['events'] if e['kind']=='backtrack']
        self.assertEqual(len(events), len(old_events))
        for new, old in zip(events, old_events):
            self.assertEqual(new['selected_id'], old['selected_id'])

    def test_lookahead_can_choose_higher_window_mean_and_reuses_prediction(self):
        class Controlled(Backend):
            def predict(self, state):
                if isinstance(state, Prediction):
                    return state
                self.calls.append(state)
                if len(state) < 2:
                    h = [1, 4][len(state)]
                elif len(state) == 2:
                    h = {0: 6, 1: 2, 2: 3}[state[1]]
                else:
                    h = 10 if state[1] == 1 else 0
                return Prediction(state, h)
        results = {}
        for method in ('search_mean', 'search_lookahead'):
            b = Controlled()
            with patch('window_full_policies.trigger', side_effect=lambda hs, s, cfg: (len(hs)==3, {})):
                zs, hs, events = generate(b, (), 4, method, lambda p: 0, lambda p: 0,
                                          Config(warmup=1, max_window=2))
            results[method] = events[0]
            self.assertEqual(zs[1], 1 if method=='search_mean' else 2)
            if method=='search_lookahead':
                self.assertEqual(b.calls.count(tuple(zs[:3])), 1)
                self.assertEqual(sum(c['lookahead_entropy'] is not None for c in events[0]['candidates']), 2)
        self.assertEqual(results['search_mean']['selected_mean_entropy'], 3)
        self.assertEqual(results['search_lookahead']['selected_mean_entropy'], 3.5)

    def test_guard_ties_keep_original_and_terminal_lookahead_is_disabled(self):
        for method in ('retry_guard', 'search_lookahead'):
            b = Backend()
            with patch('window_full_policies.trigger', return_value=(True, {})):
                zs, hs, events = generate(b, (), 2, method, lambda p: 0, lambda p: 1,
                                          Config(warmup=1, max_window=1))
            self.assertEqual(zs[-1], 0 if method=='retry_guard' else 1)
            self.assertTrue(all(c['lookahead_entropy'] is None for c in events[0]['candidates']))
            self.assertEqual(len(b.calls), 2)

    def test_array_covers_four_complete_sets_without_overlap(self):
        seen = {m: [] for m in METHODS}
        for task in range(128):
            method, shard, ids = task_mapping(task, 32)
            seen[method].extend(ids)
        for ids in seen.values():
            self.assertEqual(sorted(ids), list(range(553)))
        self.assertEqual(sum(len(ids)*4 for ids in seen.values()), 8848)

    def test_aggregate_records_use_window_weighting_and_keep_retry_entropy(self):
        b = Backend()
        zs, hs, events = generate(b, (), 40, 'retry_guard', b.sample, lambda p: 1, Config(warmup=2))
        stats = summarize(events, 576)
        result = aggregate_statistics([{'statistics': stats, 'final_image_mean_entropy': 4.0}]*2)
        self.assertEqual(result['total_checks'], len(events)*2)
        self.assertAlmostEqual(result['retry_window_mean_entropy'], sum(e['retry_mean_entropy'] for e in events)/len(events))


if __name__ == '__main__':
    unittest.main()
