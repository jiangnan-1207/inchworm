# Three-strategy GenEval comparison on 100 prompts

This is the downstream image-quality experiment following WINDOW_SHADOW.md.
The 100 distinct prompts, selection order (shuffle seed 20261204), main sampling
seeds (42 + selected prompt index), Janus-Pro-1B weights, CFG=5, temperature=1,
BF16 and 384-pixel resolution match the shadow experiment.

Generate 100 complete images per strategy, 300 total:

| Strategy | At each trigger |
|---|---|
| backbone | No branching or edits; ordinary autoregressive sampling |
| retry_always | Resample the whole window once from slow through fast; adopt it even if entropy increases |
| search_mean | Up to 4 highest-entropy sites, 2 highest-probability non-original tokens per site; regenerate each suffix to fast; adopt the candidate with lowest whole-window mean entropy |

The search uses all candidates, ties choosing the earliest candidate ID. There
is no original-path guard, adaptive temperature, high-G site selection, N-stage
filter or lookahead score. It reuses original Inchworm's branching mechanism but
is not the full original mean-plus-lookahead selector. No backtrack cap applies.

Each strategy starts from the same prompt and numeric main seed. Branch sampling
has a separate stream: seed+2**62 for retry and seed+2**63 for search suffixes.
Once a strategy adopts a new path, its future context/windows/triggers can differ.
The main stream draws the next token after an adopted window; branch draws never
advance that stream. This is a comparison of complete generation policies, not
the same-window observational comparison. It does not establish individual
window-level causal effects or statistical significance.

## Submit

Reuse the existing configured Janus and GenEval environments and assets:

```bash
export CONFIG_FILE=/absolute/path/to/existing/configs/local.sh
export ASSETS_ROOT=/absolute/path/to/existing/assets-checkout
export THREE_EVAL_ROOT=/absolute/writable/project/path/to/new-results
bash scripts/submit_window_three_geneval.sh --check-only
bash scripts/submit_window_three_geneval.sh --submit
```

The launcher submits one 4-shard generation array (25 prompts, all 3 strategies
per shard), at most 2 concurrent GPUs by default, then a scoring job with an
`afterok` dependency on the entire generation array. Each job uses one GPU,
4 CPUs, 64 GB memory and a 2-hour limit by default; local config can override
resources. `THREE_EVAL_CONCURRENT`, `THREE_EVAL_GENERATION_WALLTIME`, and
`THREE_EVAL_SCORE_WALLTIME` override concurrency/time limits. A journal prevents
accidental duplicate submissions. If generation fails, inspect it instead of
relaunching everything; the score job will wait. Completed image receipts allow
generation to resume with identical code/config.

Outputs go to the project result root, including logs, images, per-image entropy
and token traces, settings, seeds, source hashes and asset revision records.
Merged image directories are links to shards inside this SAME project run root;
preserve the whole run root together when backing it up.

## Score definition and outputs

The evaluator uses the existing official GenEval detector/CLIP scoring routines
and thresholds. It checks all 100 image receipts per strategy, checks the exact
returned filename set, and reports all six task categories. Overall is the
unweighted mean of those six category scores, not a pooled image-pass fraction.
It is labeled `scope=subset100`, `formal_complete_benchmark=false` throughout.
Do not report it as the 553-prompt, 4-images-per-prompt benchmark, and do not
compare its raw overall directly against the old full-set baseline.

```bash
cat "$THREE_EVAL_ROOT/logs/submissions.txt"
jobs=$(awk -F= '$1=="generation" || $1=="score" {print $2}' "$THREE_EVAL_ROOT/logs/submissions.txt" | paste -sd, -)
sacct -X -j "$jobs" --format=JobID%24,JobName%24,State%24,Elapsed,ExitCode
cat "$THREE_EVAL_ROOT/merged/evaluation/three_strategy_comparison.json"
```

The comparison contains per-category scores, overall, differences in percentage
points relative to the new matching backbone group, average full-image entropy,
and average trigger counts. `merged/evaluation/<strategy>.jsonl` stores per-image
judgments. `shards/<index>/<strategy>/<prompt_id>/trace.json` contains tokens,
entropies and adopted-window/candidate records.

Local tests cover plain-backbone sampling, exact equivalence of the retry policy
to the previous always-adopt controller, selected candidate/cache continuation,
tie adoption without a guard, subset completeness and six-category macro averaging.
GPU model generation and detector scoring must run on the server.
