import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from protocol import TASKS, atomic_json, commit_image, sha
from run_window_three_geneval import score
from window_adopt import METHODS


class Image:
    def save(self, path, format):
        Path(path).write_bytes(b'fake image for receipt test')


class PipelineTests(unittest.TestCase):
    def test_three_methods_merge_verify_and_compare_with_mocked_gpu_evaluator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(root=root, run=root/'run', data_root=root/'assets')
            rows = [{'prompt': f'prompt {i}', 'tag': TASKS[i % 6]} for i in range(553)]
            spec = {'prompts': [{'prompt_id': i, **rows[i]} for i in range(100)]}
            for index in range(4):
                shard = args.run/'shards'/str(index)
                atomic_json(shard/'run_spec.json', spec)
                for i in range(index, 100, 4):
                    for method in METHODS:
                        folder = shard/method/f'{i:05d}'
                        atomic_json(folder/'trace.json', {'test': True})
                        commit_image(shard, method, i, 0, rows[i], spec, Image(), {
                            'seed': 42+i, 'method': method, 'checks': 2,
                            'final_image_mean_entropy': 4.0,
                            'trace_sha256': sha(folder/'trace.json')})

            def fake_evaluator(command, check):
                self.assertTrue(check)
                if command[-1] == 'evaluate':
                    for n, method in enumerate(METHODS):
                        atomic_json(args.run/'merged/evaluation'/f'{method}.summary.json', {
                            'images': 100, 'formal_complete_benchmark': False,
                            'overall': .5 + n*.1, 'task_scores': {tag: .5+n*.1 for tag in TASKS}})
            # Windows may not grant symlink creation. Copy targets for this
            # integration test only; Linux production always uses symlinks.
            def link(path, target, target_is_directory=False):
                shutil.copytree(target, path)
            with patch('run_window_three_geneval.manifest', return_value=spec), \
                 patch('run_window_three_geneval.subprocess.run', side_effect=fake_evaluator) as evaluator, \
                 patch('builtins.print'):
                if os.name == 'nt':
                    with patch.object(Path, 'symlink_to', link):
                        score(args, rows)
                else:
                    score(args, rows)
                self.assertEqual(evaluator.call_count, 2)
            result = json.loads((args.run/'merged/evaluation/three_strategy_comparison.json').read_text())
            self.assertFalse(result['formal_complete_benchmark'])
            self.assertEqual(set(result['results']), set(METHODS))
            self.assertEqual(sum(result['task_prompt_counts'].values()), 100)
            self.assertAlmostEqual(result['delta_percentage_points_vs_backbone']['search_mean'], 20)


if __name__ == '__main__':
    unittest.main()
