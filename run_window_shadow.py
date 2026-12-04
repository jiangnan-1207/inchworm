"""100 distinct prompts, three paired shadow-window entropy experiments."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
from statistics import mean

from inchworm_core import Config
from protocol import atomic_json, bind_run, load_prompts, sha
from window_shadow import observe, summarize

SOURCES = ("window_shadow.py", "run_window_shadow.py", "inchworm_core.py",
           "janus_backend.py", "run_window_retry.py", "protocol.py")


def select_prompts(path):
    rows = load_prompts(path)
    ids = list(range(len(rows)))
    random.Random(20261204).shuffle(ids)
    selected, seen = [], set()
    for i in ids:
        if rows[i]["prompt"] not in seen:
            selected.append({"prompt_id": i, **rows[i]})
            seen.add(rows[i]["prompt"])
        if len(selected) == 100:
            break
    if len(selected) != 100:
        raise ValueError("Need 100 distinct prompts")
    return selected


def specification(args):
    source = Path(__file__).resolve().parent
    return {
        "model": "Janus-Pro-1B", "mode": "paired_shadow_original_main_path",
        "prompts": select_prompts(args.prompts), "selection_seed": 20261204,
        "first_pass_seed": "42 + selected_prompt_index",
        "retry_seed": "first_pass_seed + 2**62",
        "candidate_suffix_seed": "first_pass_seed + 2**63",
        "config": asdict(Config()), "image_tokens": 576, "images": 100,
        "cfg_scale": 5.0, "temperature": 1.0, "entropy_unit": "nats",
        "alternative_tokens": "top 2 probabilities excluding original; independent sites",
        "selection_score": "minimum mean entropy over whole window; ties use candidate id",
        "lookahead": False, "original_path_in_candidate_pool": False,
        "positions": "up to 4 highest entropy sites; ties use earliest position",
        "shards": args.shards, "model_directory": str(args.data_root.resolve() / "models/Janus-Pro-1B"),
        "source_sha256": {name: sha(source / name) for name in SOURCES},
    }


def read_image(folder, spec, index):
    record = folder / "result.json"
    if not record.exists():
        return None
    data = json.loads(record.read_text())
    if data["specification"] != spec or data["index"] != index:
        raise ValueError(f"Conflicting image receipt: {folder}")
    for name, digest in data["files_sha256"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"Damaged output: {folder / name}")
    return data


def generate(args):
    import numpy as np
    from PIL import Image
    import torch
    from janus_backend import JanusBackend
    from run_window_retry import load_janus, prepare_prompt

    spec = specification(args)
    shard = args.out / "shards" / str(args.shard)
    bind_run(shard, spec)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, processor = load_janus(args.data_root)
    runtime = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
    verified = False
    for index in range(args.shard, 100, args.shards):
        folder = shard / f"image_{index:03d}"
        if read_image(folder, spec, index):
            print("RESUME_SKIP", index, flush=True)
            continue
        row, seed = spec["prompts"][index], 42 + index
        folder.mkdir(parents=True, exist_ok=True)
        initial = prepare_prompt(model, processor, row["prompt"])
        backend = JanusBackend(model)
        generators = [torch.Generator(device=backend.device).manual_seed(seed + offset)
                      for offset in (0, 2**62, 2**63)]

        def draw(p, rng):
            return int(torch.multinomial(p.probabilities, 1, generator=rng).item())

        events = []
        with torch.inference_mode():
            tokens, hs = observe(backend, initial, 576,
                                 lambda p: draw(p, generators[0]),
                                 lambda p: draw(p, generators[1]),
                                 lambda p: draw(p, generators[2]), events.append)
            # Direct replay validates RNG isolation AND saved-cache integrity on GPU.
            if not verified:
                plain = JanusBackend(model)
                state, reference, reference_h = initial, [], []
                rng = torch.Generator(device=backend.device).manual_seed(seed)
                for _ in range(576):
                    p = plain.predict(state)
                    z = draw(p, rng)
                    reference.append(z)
                    reference_h.append(p.entropy)
                    state = plain.append(p, z)
                if reference != tokens or reference_h != hs:
                    raise RuntimeError("SHADOW_CHANGED_BASELINE: tokens/entropy differ from plain replay")
                verified = True
                print("BASELINE_REPLAY_EXACT_OK", index, flush=True)
                del state, p, plain
            codes = torch.tensor([tokens], device=backend.device, dtype=torch.int)
            decoded = model.gen_vision_model.decode_code(codes, shape=[1, 8, 24, 24])
            pixels = decoded.float().cpu().numpy().transpose(0, 2, 3, 1)[0]
            Image.fromarray(np.clip((pixels + 1) * 127.5, 0, 255).astype(np.uint8)).save(folder / "backbone.png")
        checks = folder / "checks.jsonl"
        checks.write_text("".join(json.dumps(e, allow_nan=False) + "\n" for e in events))
        atomic_json(folder / "tokens.json", {"tokens": tokens, "entropies": hs})
        stats = summarize(events, 576)
        expected = 576 + sum(e["window_length"] - 1 + sum(
            e["fast"] - c["site_position_1based"] for c in e["candidates"]
        ) for e in events)
        if backend.forward_calls != expected:
            raise RuntimeError("Unexpected model forward count")
        atomic_json(folder / "result.json", {
            "index": index, "prompt": row, "seed": seed, "specification": spec,
            "runtime": runtime, "statistics": stats, "final_backbone_mean_entropy": mean(hs),
            "model_forward_calls_including_shadow": backend.forward_calls,
            "files_sha256": {name: sha(folder / name) for name in ("checks.jsonl", "tokens.json", "backbone.png")},
        })
        print(f"IMAGE_DONE index={index} checks={len(events)} coverage={stats['window_coverage_fraction']:.4f}", flush=True)
    atomic_json(shard / "completed.json", {"indices": list(range(args.shard, 100, args.shards)), "status": "completed"})
    print("WINDOW_SHADOW_SHARD_OK", args.shard, flush=True)


def aggregate(root):
    specs = sorted((root / "shards").glob("*/run_spec.json"))
    if not specs:
        raise ValueError("No shard specifications yet")
    spec = json.loads(specs[0].read_text())
    images, all_events, window_rows = [], [], []
    missing = []
    for index in range(100):
        shard = root / "shards" / str(index % spec["shards"])
        if not (shard / "run_spec.json").exists():
            missing.append(index)
            continue
        if json.loads((shard / "run_spec.json").read_text()) != spec:
            raise ValueError("Shard specifications differ")
        folder = shard / f"image_{index:03d}"
        record = read_image(folder, spec, index)
        if record is None:
            missing.append(index)
            continue
        events = [json.loads(line) for line in (folder / "checks.jsonl").read_text().splitlines()]
        if summarize(events, 576) != record["statistics"]:
            raise ValueError("Summary/checks mismatch")
        all_events.extend(events)
        images.append(record)
        for event in events:
            window_rows.append({"image_index": index, "prompt_id": record["prompt"]["prompt_id"],
                **{key: event[key] for key in ("check", "slow", "fast", "window_length",
                    "trigger_position_1based", "trigger_token_id", "original_mean_entropy",
                    "retry_mean_entropy", "search_mean_entropy", "original_minus_retry",
                    "original_minus_search", "retry_minus_search")}})
    print(f"Completed images: {len(images)}/100", flush=True)
    if missing:
        print("Not final; missing image indices:", missing, flush=True)
        return
    # Positions repeat across images: coverage must be summed per image, not unioned globally.
    combined = summarize(all_events, 576)
    summary = {
        "status": "completed", "images": 100, "distinct_prompts": 100,
        "scope": "100-prompt paired window diagnostic; no GenEval quality score",
        "main_path": "pure backbone", "entropy_unit": "nats",
        "total_image_tokens": 57600, "total_checks": len(all_events),
        "mean_checks_per_image": len(all_events) / 100,
        "trigger_position_fraction": sum(x["statistics"]["checks"] for x in images) / 57600,
        "window_coverage_fraction": sum(x["statistics"]["window_covered_tokens"] for x in images) / 57600,
        "all_windows": combined["all_windows"],
        "single_token_windows": combined["single_token_windows"],
        "multi_token_windows": combined["multi_token_windows"],
        "mean_final_backbone_entropy": mean(x["final_backbone_mean_entropy"] for x in images),
        "interpretation": "Search evaluates up to 8 branches, retry only 1; entropy minimum alone is not image-quality evidence.",
    }
    def csv_write(name, rows):
        if not rows:
            return
        with (root / name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    csv_write("windows.csv", window_rows)
    csv_write("images.csv", [{"image_index": x["index"], "prompt": x["prompt"]["prompt"],
        "checks": x["statistics"]["checks"],
        "trigger_position_fraction": x["statistics"]["trigger_position_fraction"],
        "window_coverage_fraction": x["statistics"]["window_coverage_fraction"],
        "trigger_positions_1based": json.dumps(x["statistics"]["trigger_positions_1based"]),
        "trigger_token_ids": json.dumps(x["statistics"]["trigger_token_ids"])} for x in images])
    atomic_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    if args.summarize:
        aggregate(args.out)
    else:
        if not args.data_root or not args.prompts or not 0 <= args.shard < args.shards <= 100:
            parser.error("Need data root, prompts and valid shard bounds")
        generate(args)


if __name__ == "__main__":
    main()
