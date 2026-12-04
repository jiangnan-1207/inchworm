import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from inchworm_core import Config
from protocol import atomic_json, sha
from run_window_shadow import aggregate, read_image
from window_shadow import observe, summarize


@dataclass(frozen=True)
class Prediction:
    prefix: tuple
    entropy: float


class Backend:
    def predict(self, prefix):
        return Prediction(prefix, 1 + len(prefix) % 5 + sum(prefix) / 10)

    def append(self, p, token):
        return (*p.prefix, token)

    def alternatives(self, p, original, count):
        return [i for i in (1, 2, 3) if i != original][:count]


class ShadowTests(unittest.TestCase):
    def run_case(self, length=14, window=6):
        events, main_prefixes = [], []

        def sample(p):
            main_prefixes.append(p.prefix)
            return 0

        with patch("window_shadow.trigger", side_effect=lambda hs, s, cfg: (len(hs) - s >= window, {})):
            tokens, hs = observe(Backend(), (), length, sample, lambda p: 3,
                                 lambda p: 4, events.append,
                                 Config(warmup=2, max_window=window))
        return events, main_prefixes, tokens, hs

    def test_main_path_and_cached_prefixes_are_unchanged_by_every_branch(self):
        events, prefixes, tokens, hs = self.run_case()
        self.assertEqual(tokens, [0] * 14)
        self.assertEqual(prefixes, [tuple([0] * i) for i in range(14)])
        self.assertEqual(hs, [1 + i % 5 for i in range(14)])
        self.assertEqual([(e["slow"], e["fast"]) for e in events], [(2, 8), (8, 14)])
        for event in events:
            self.assertEqual(event["retry_tokens"], [3] * 6)
            self.assertEqual(event["retry_entropies"][0], event["original_entropies"][0])
            self.assertEqual(event["trigger_token_id"], 0)
            self.assertEqual(event["trigger_position_1based"], event["fast"])
            for c in event["candidates"]:
                site = c["site_position_1based"] - 1
                prefix = [0] * site + [c["alternative_token_id"]]
                expected_h = hs[event["slow"]:site + 1]
                for _ in range(site + 1, event["fast"]):
                    expected_h.append(Backend().predict(tuple(prefix)).entropy)
                    prefix.append(4)
                self.assertEqual(c["entropies"], expected_h)
                self.assertEqual(c["tokens"], prefix[event["slow"]:])

    def test_all_eight_candidates_ranked_by_window_mean_only(self):
        events, _, _, hs = self.run_case()
        for e in events:
            self.assertEqual(len(e["candidates"]), 8)
            expected = sorted(range(e["slow"], e["fast"]), key=lambda i: (-hs[i], i))[:4]
            self.assertEqual(e["candidate_sites_1based"], [i + 1 for i in expected])
            winner = min(e["candidates"], key=lambda c: (sum(c["entropies"]) / 6, c["id"]))
            self.assertEqual(e["selected_candidate_id"], winner["id"])
            self.assertEqual(e["search_mean_entropy"], winner["mean_entropy"])
        summary = summarize(events, 14)
        self.assertEqual(summary["trigger_position_fraction"], 2 / 14)
        self.assertEqual(summary["window_coverage_fraction"], 12 / 14)
        self.assertEqual(summary["actual_main_path_replacements"], 0)

    def test_single_token_windows_and_final_boundary_need_no_lookahead(self):
        events, _, tokens, _ = self.run_case(length=5, window=1)
        self.assertEqual(tokens, [0] * 5)
        self.assertEqual(len(events), 3)
        for e in events:
            self.assertEqual(len(e["candidates"]), 2)
            self.assertEqual(e["original_mean_entropy"], e["retry_mean_entropy"])
            self.assertEqual(e["original_mean_entropy"], e["search_mean_entropy"])
            self.assertEqual(e["selected_candidate_id"], 0)
        self.assertEqual(summarize(events, 5)["single_token_windows"]["windows"], 3)

    def test_real_trigger_and_no_trigger(self):
        events = []
        tokens, _ = observe(Backend(), (), 40, lambda p: 0, lambda p: 3,
                            lambda p: 4, events.append, Config(warmup=2))
        self.assertTrue(events)
        self.assertEqual(tokens, [0] * 40)
        events.clear()
        observe(Backend(), (), 5, lambda p: 0, lambda p: 3,
                lambda p: 4, events.append, Config(warmup=10))
        self.assertEqual(events, [])
        self.assertIsNone(summarize(events, 5)["all_windows"]["retry_window_mean_entropy"])

    def test_aggregation_sums_coverage_across_images_and_checks_receipts(self):
        events, _, _, _ = self.run_case(length=5, window=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = {"shards": 4}
            for i in range(100):
                shard = root / "shards" / str(i % 4)
                if not (shard / "run_spec.json").exists():
                    atomic_json(shard / "run_spec.json", spec)
                folder = shard / f"image_{i:03d}"
                folder.mkdir()
                checks = folder / "checks.jsonl"
                checks.write_text("".join(json.dumps(e) + "\n" for e in events))
                atomic_json(folder / "result.json", {
                    "index": i, "specification": spec, "statistics": summarize(events, 576),
                    "prompt": {"prompt_id": i, "prompt": f"prompt {i}"},
                    "final_backbone_mean_entropy": 2,
                    "files_sha256": {"checks.jsonl": sha(checks)},
                })
            with patch("builtins.print"):
                aggregate(root)
            data = json.loads((root / "summary.json").read_text())
            self.assertEqual(data["total_checks"], 300)
            self.assertEqual(data["window_coverage_fraction"], 300 / 57600)
            self.assertEqual(data["all_windows"]["windows"], 300)
            checks.write_text("corrupt")
            with self.assertRaises(ValueError):
                read_image(folder, spec, 99)


if __name__ == "__main__":
    unittest.main()
