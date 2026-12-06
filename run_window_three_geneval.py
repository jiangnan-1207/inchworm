"""Three adopted-path strategies, the same 100 prompts as the shadow experiment."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from inchworm_core import Config
from protocol import atomic_json, bind_run, commit_image, completed, load_prompts, paths, sha, validate_outputs, TASKS
from run_window_shadow import select_prompts
from window_adopt import METHODS, generate

SOURCE = Path(__file__).resolve().parent


def manifest(args):
    return {"scope": "subset100", "formal_complete_benchmark": False,
            "prompts": select_prompts(args.root / "benchmarks/geneval/prompts/evaluation_metadata.jsonl"),
            "seed_rule": "42 + selected_prompt_index", "samples_per_prompt": 1,
            "branch_seed_offsets": {"retry_always": 2**62, "search_mean": 2**63},
            "model": "Janus-Pro-1B", "shards": 4, "config": asdict(Config()),
            "cfg": 5.0, "temperature": 1.0, "resolution": 384,
            "selection": "all candidates, minimum window mean only; tie earliest id",
            "original_guard": False, "lookahead": False, "adopt_selected_path": True,
            "asset_revisions": json.loads((args.root / "benchmarks/setup_records/model_revisions_v1.json").read_text()),
            "source_sha256": {n: sha(SOURCE / n) for n in (
                "window_adopt.py", "run_window_three_geneval.py", "run_window_shadow.py",
                "run_window_retry.py", "janus_backend.py", "inchworm_core.py", "protocol.py",
                "evaluate_window_subset.py")}}


def generate_shard(args, rows):
    import torch
    import numpy as np
    from PIL import Image
    from janus_backend import JanusBackend
    from run_window_retry import load_janus, prepare_prompt
    spec = manifest(args)
    out = args.run / "shards" / str(args.index)
    bind_run(out, spec)
    indices = list(range(args.index, 100, 4))
    ids = [spec["prompts"][i]["prompt_id"] for i in indices]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = None
    for index, prompt_id in zip(indices, ids):
        initial = None
        seed = 42 + index
        for method in METHODS:
            if completed(*paths(out, method, prompt_id, 0), spec, rows[prompt_id]):
                continue
            if model is None:
                model, processor = load_janus(args.data_root)
            if initial is None:
                initial = prepare_prompt(model, processor, rows[prompt_id]["prompt"])
            backend = JanusBackend(model)
            rng = torch.Generator(device=backend.device).manual_seed(seed)
            branch_rng = torch.Generator(device=backend.device).manual_seed(
                seed + spec["branch_seed_offsets"].get(method, 2**62))

            def draw(p, generator):
                return int(torch.multinomial(p.probabilities, 1, generator=generator).item())

            with torch.inference_mode():
                zs, hs, events = generate(backend, initial, 576, method,
                    lambda p: draw(p, rng), lambda p: draw(p, branch_rng))
                decoded = model.gen_vision_model.decode_code(
                    torch.tensor([zs], device=backend.device, dtype=torch.int), shape=[1, 8, 24, 24])
                pixels = decoded.float().cpu().numpy().transpose(0, 2, 3, 1)[0]
                image = Image.fromarray(np.clip((pixels + 1) * 127.5, 0, 255).astype(np.uint8))
            folder = out / method / f"{prompt_id:05d}"
            atomic_json(folder / "trace.json", {"tokens": zs, "entropies": hs, "checks": events})
            commit_image(out, method, prompt_id, 0, rows[prompt_id], spec, image, {
                "method": method, "seed": seed, "selected_prompt_index": index,
                "checks": len(events), "changed_windows": sum(e["original_tokens"] != e["selected_tokens"] for e in events),
                "final_image_mean_entropy": mean(hs), "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(), "trace_sha256": sha(folder / "trace.json")})
            print("IMAGE_OK", method, index, "checks", len(events), flush=True)
    for method in METHODS:
        validate_outputs(out, method, rows, ids, 1)
    atomic_json(out / "completed.json", {"images": len(ids) * 3, "status": "completed"})


def merge_subset(args, rows):
    expected = manifest(args)
    out = args.run / "merged"
    bind_run(out, expected)
    for index in range(4):
        shard = args.run / "shards" / str(index)
        if json.loads((shard / "run_spec.json").read_text()) != expected:
            raise ValueError("Source/config/prompt manifest mismatch")
        ids = [expected["prompts"][i]["prompt_id"] for i in range(index, 100, 4)]
        for method in METHODS:
            validate_outputs(shard, method, rows, ids, 1)
            for i in ids:
                source = shard / method / f"{i:05d}"
                record = json.loads(paths(shard, method, i, 0)[1].read_text())
                selected_index = next(j for j, r in enumerate(expected["prompts"]) if r["prompt_id"] == i)
                if record["seed"] != 42 + selected_index or record["method"] != method:
                    raise ValueError("Wrong method/seed in receipt")
                if record["trace_sha256"] != sha(source / "trace.json"):
                    raise ValueError("Damaged trace")
                target = out / method / f"{i:05d}"
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink():
                    if target.resolve() != source.resolve():
                        raise ValueError("Wrong merge link")
                elif target.exists():
                    raise ValueError("Unexpected merge target")
                else:
                    target.symlink_to(source.resolve(), target_is_directory=True)
    ids = [p["prompt_id"] for p in expected["prompts"]]
    atomic_json(out / "prompt_ids.json", ids)
    return out, ids


def score(args, rows):
    out, ids = merge_subset(args, rows)
    cmd = [sys.executable, str(SOURCE / "evaluate_window_subset.py"),
           "--root", str(args.root), "--scratch", str(args.data_root), "--out", str(out),
           "--prompt-ids", str(out / "prompt_ids.json"), "--stage"]
    subprocess.run([*cmd, "preflight"], check=True)
    subprocess.run([*cmd, "evaluate"], check=True)
    results = {}
    for method in METHODS:
        result = json.loads((out / "evaluation" / f"{method}.summary.json").read_text())
        if result["images"] != 100 or result["formal_complete_benchmark"]:
            raise ValueError("Invalid subset summary")
        receipts = [json.loads(paths(out, method, i, 0)[1].read_text()) for i in ids]
        results[method] = {**result,
            "mean_final_image_entropy": mean(r["final_image_mean_entropy"] for r in receipts),
            "mean_checks_per_image": mean(r["checks"] for r in receipts)}
    comparison = {"scope": "same 100-prompt subset, 1 image per prompt per strategy",
        "formal_complete_benchmark": False, "images_per_strategy": 100,
        "task_prompt_counts": {t: sum(rows[i]["tag"] == t for i in ids) for t in TASKS},
        "results": results,
        "delta_percentage_points_vs_backbone": {m: 100 * (results[m]["overall"] - results["backbone"]["overall"])
                                                  for m in METHODS[1:]}}
    atomic_json(out / "evaluation" / "three_strategy_comparison.json", comparison)
    print("THREE_STRATEGY_GENEVAL_OK", json.dumps(comparison), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("generate", "score"))
    for name in ("root", "data-root", "run"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.index < 4:
        p.error("index must be 0..3")
    rows = load_prompts(args.root / "benchmarks/geneval/prompts/evaluation_metadata.jsonl")
    (generate_shard if args.phase == "generate" else score)(args, rows)


if __name__ == "__main__":
    main()
