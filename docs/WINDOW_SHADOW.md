# Same-window Janus-Pro-1B entropy diagnostics

This experiment uses 100 distinct prompts selected reproducibly from the pinned
GenEval prompt file (selection seed 20261204), with one backbone image per prompt.
It is a window diagnostic, not a full GenEval quality benchmark.

All three measurements share the exact original prefix and window. The main
path always keeps the pure Janus token sequence. Branches are not adopted and
are not decoded into separate complete images.

1. **Original**: sample the pure Janus backbone, observing the existing Inchworm
   trigger. Save each triggered window, its original token IDs and entropies.
2. **Retry**: from that same prefix, resample the entire window once, including
   its first token. Record the new window tokens and mean entropy.
3. **Search**: choose up to 4 original-window sites with highest entropy (ties:
   earlier site). At each site, force each of the 2 most probable non-original
   tokens, independently. Regenerate its suffix to the original fast pointer
   using normal sampling. Rank all resulting windows by their mean entropy;
   ties use candidate ID. Original tokens before the branch site remain in the
   window mean. No lookahead, N-survivor stage, original-path guard, adaptive
   temperature or high-G site selection is applied.

The third experiment reuses the original Inchworm branching mechanism, but its
mean-only selection is the specifically requested diagnostic, not the complete
original Inchworm final mean-plus-lookahead algorithm.

Main sampling, full-window retry, and candidate-suffix sampling have independent
GPU random streams. Each worker verifies its first newly generated image against
a plain backbone replay, requiring identical token IDs and entropies. All
triggered windows are processed; there is no backtrack-count cap.

## Measurement conventions

- `slow` and `fast` are token counts. Window `(slow, fast]` contains 1-based
  positions `slow+1` through `fast`. Vocabulary token IDs are logged separately.
- A trigger position is the fast boundary when the window test fires. It does
  not imply that the last token alone caused the trigger.
- `trigger_position_fraction`: distinct trigger boundary positions / 576.
- `window_coverage_fraction`: union of positions in triggered windows / 576.
  Warmup and non-triggered windows remain in the denominator. Actual main-path
  replacements are zero because this is an observer.
- Entropy is in nats, measured on the normalized actual BF16 CFG=5,
  temperature=1 sampling probabilities using FP32 for measurement.
- The candidate's branch-site entropy is the original predictive entropy;
  subsequent entropies use the changed context. Thus a single-token window has
  equal entropy in all three measurements. Single-token and multi-token windows
  are reported separately.
- Window means weight windows equally. Token-weighted means weight by window
  length. Both are reported on the same triggered windows across methods.
- Search receives up to 8 candidate paths versus retry's 1. A lower entropy
  minimum is not evidence that final images better satisfy the prompt.

## Run on an existing configured server

Use the existing Janus environment and model weights. No downloads or new
environment are needed. In the checkout containing these files:

```bash
export CONFIG_FILE=/absolute/path/to/existing/configs/local.sh
export ASSETS_ROOT=/absolute/path/to/existing/assets-checkout
export SHADOW_ROOT=/absolute/writable/path/to/new-shadow-results
bash scripts/submit_window_shadow.sh --check-only
bash scripts/submit_window_shadow.sh --submit
```

The assets checkout must contain
`benchmarks/geneval/prompts/evaluation_metadata.jsonl`. The output root should be
on a filesystem with available space AND file quota. The launcher validates
prompts and output writability. It submits 4 shards of 25 images, at most 2 GPUs
concurrently, 1 GPU / 4 CPUs / 64 GB / 2 hours per worker by default. Runtime is
not guaranteed; `SHADOW_WALLTIME` can override the time limit. Resources otherwise
come from the existing local config. A submission journal prevents accidental
duplicate launches. Do not remove it just to resubmit a pending job.

## Inspect and summarize

```bash
cat "$SHADOW_ROOT/logs/submissions.txt"
job=$(awk -F= '$1=="generation" {print $2}' "$SHADOW_ROOT/logs/submissions.txt")
sacct -X -j "$job" --format=JobID%24,State%24,Elapsed,ExitCode
python run_window_shadow.py --summarize --out "$SHADOW_ROOT"
```

Summarization requires only Python's standard library; it can run on the login
node. Before all 100 images complete it reports progress and missing indices,
without emitting final results. Once complete, it verifies file checksums and
writes:

- `summary.json`: aggregate coverage, entropy comparisons, lower/equal/higher
  counts, and separate single-/multi-token-window summaries.
- `images.csv`: one row per image, prompt, trigger positions/token IDs, coverage.
- `windows.csv`: one row per paired window with the three means and differences.
- `shards/<shard>/image_<index>/backbone.png`: the unmodified backbone image.
- `checks.jsonl` in each image folder: complete window, retry, all candidates,
  chosen candidate and token-level entropy records.
- `tokens.json`: complete original image token sequence and entropies.
- `result.json`: per-image statistics, exact source/config/prompt manifest,
  runtime and output hashes; written last as completion receipt.

If a worker fails, inspect its `.err` and `.out` first. Valid completed images
are resumable; the runner rejects changed source/config and damaged outputs.
The launcher deliberately does not automatically cancel or duplicate old jobs.
