"""Generate and score the two whole-window retry strategies on full GenEval."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from four_task_protocol import full_shard_ids
from inchworm_core import Config
from merge_full import merge
from protocol import (
    PROMPT_SHA256, TASKS, atomic_json, bind_run, commit_image, completed,
    load_prompts, paths, seed_for, sha, validate_outputs,
)
from run_window_retry import IMAGE_TOKENS, STRATEGIES, generate_image, load_janus, prepare_prompt

SOURCE = Path(__file__).resolve().parent
METHODS = {strategy: f"janus1b_{strategy}" for strategy in STRATEGIES}
SAMPLES = 4


def generate_shard(args, rows):
    import torch

    ids = full_shard_ids(args.shard_index, args.shards)
    config = Config()
    shared = {
        "scope": "full_shard",
        "formal_complete_benchmark": False,
        "model": "janus1b",
        "shards": args.shards,
        "shard_index": args.shard_index,
        "prompt_ids": ids,
        "prompt_sha256": PROMPT_SHA256,
        "samples_per_prompt": SAMPLES,
        "seed_rule": "42 + 4*original_prompt_id + sample_id",
        "retry_seed_rule": "seed + 2**63",
        "controller_config": asdict(config),
        "selection_score": "window_mean_entropy_nats",
        "batch_size": 1,
        "dtype": "bf16",
        "cfg": 5.0,
        "base_temperature": 1.0,
        "allow_tf32": False,
        "resolution": 384,
        "image_tokens": IMAGE_TOKENS,
        "source_sha256": {name: sha(SOURCE / name) for name in (
            "run_window_retry_geneval.py", "run_window_retry.py", "window_retry.py",
            "inchworm_core.py", "janus_backend.py", "protocol.py",
        )},
        "asset_revisions": json.loads(
            (args.root / "benchmarks/setup_records/model_revisions_v1.json").read_text()
        ),
    }
    outputs = {}
    for strategy, method in METHODS.items():
        out = args.run / "shards" / f"{method}_{args.shard_index}"
        spec = {
            **shared, "method": method, "variant": strategy,
            "keep_lower_entropy": STRATEGIES[strategy],
        }
        bind_run(out, spec)
        outputs[strategy] = (out, spec)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = None
    for i in ids:
        initial = None
        for j in range(SAMPLES):
            for strategy, (out, spec) in outputs.items():
                method = METHODS[strategy]
                if completed(*paths(out, method, i, j), spec, rows[i]):
                    continue
                if model is None:
                    model, processor = load_janus(args.data_root)
                if initial is None:
                    initial = prepare_prompt(model, processor, rows[i]["prompt"])
                seed = seed_for(i, j)
                image, _, stats = generate_image(
                    model, initial, seed, STRATEGIES[strategy], config=config,
                )
                commit_image(out, method, i, j, rows[i], spec, image, {
                    "seed": seed, "gpu": torch.cuda.get_device_name(),
                    "torch": torch.__version__, **stats,
                })
                print("WINDOW_RETRY_IMAGE_OK", method, i, j, flush=True)

    for strategy, (out, _) in outputs.items():
        count = validate_outputs(out, METHODS[strategy], rows, ids, SAMPLES)
        atomic_json(out / "completed.json", {
            "status": "completed_shard", "images": count, "prompts": len(ids),
        })
    print("WINDOW_RETRY_SHARD_OK", args.shard_index, flush=True)


def score_full(args, rows):
    out = args.run / "merged"
    specs = []
    for strategy, method in METHODS.items():
        merge(args.root, args.run, method, args.shards, out)
        coverage = json.loads((out / f"{method}.coverage.json").read_text())
        spec = coverage["specification"]
        if spec["variant"] != strategy or spec["keep_lower_entropy"] != STRATEGIES[strategy]:
            raise ValueError(f"Unexpected retry policy for {method}")
        specs.append({
            key: value for key, value in spec.items()
            if key not in {"method", "variant", "keep_lower_entropy"}
        })
    if specs[0] != specs[1]:
        raise ValueError("The two retry strategies used different sources, assets, or settings")

    cmd = [
        "--root", str(args.root), "--scratch", str(args.data_root),
        "--out", str(out), "--scope", "full", "--stage",
    ]
    subprocess.run(
        [sys.executable, str(SOURCE / "evaluate_benchmark.py"), *cmd, "preflight"],
        check=True,
    )
    import evaluate_benchmark

    evaluate_benchmark.METHODS = list(METHODS.values())
    sys.argv = [sys.argv[0], *cmd, "evaluate"]
    evaluate_benchmark.main()

    scored = {}
    for strategy, method in METHODS.items():
        result = json.loads((out / "evaluation" / f"{method}.summary.json").read_text())
        if (not result["formal_complete_benchmark"] or result["prompts"] != len(rows)
                or result["images"] != len(rows) * SAMPLES):
            raise ValueError(f"Incomplete GenEval results for {method}")
        entropies = []
        for i in range(len(rows)):
            for j in range(SAMPLES):
                _, receipt = paths(out, method, i, j)
                data = json.loads(receipt.read_text(encoding="utf-8"))
                if data["seed"] != seed_for(i, j):
                    raise ValueError(f"Wrong paired seed in {receipt}")
                entropies.append(data["final_image_mean_entropy"])
        scored[strategy] = {
            "overall": result["overall"],
            "task_scores": result["task_scores"],
            "mean_final_image_entropy": mean(entropies),
        }

    always, lower = scored["retry_always"], scored["retry_keep_lower"]
    comparison = {
        "formal_complete_benchmark": True,
        "prompts": len(rows),
        "images_per_strategy": len(rows) * SAMPLES,
        **scored,
        "keep_lower_minus_always_percentage_points": 100 * (lower["overall"] - always["overall"]),
        "task_deltas_percentage_points": {
            task: 100 * (lower["task_scores"][task] - always["task_scores"][task]) for task in TASKS
        },
    }
    atomic_json(out / "evaluation" / "window_retry_comparison.json", comparison)
    print("WINDOW_RETRY_FULL_GENEVAL_OK", json.dumps(comparison), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["generate", "score"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    full_shard_ids(args.shard_index, args.shards)
    rows = load_prompts(args.root / "benchmarks/geneval/prompts/evaluation_metadata.jsonl")
    if args.phase == "generate":
        generate_shard(args, rows)
    else:
        score_full(args, rows)


if __name__ == "__main__":
    main()
