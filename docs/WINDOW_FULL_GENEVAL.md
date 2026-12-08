# Four-policy full GenEval experiment

This supersedes neither the previous results nor their directories. It is a new,
explicitly defined run with all 553 official prompts, 4 images per prompt,
2,212 images per policy, and 8,848 images total. The prompt-file hash is verified.

## Policies

| Policy | Selection and continuation |
|---|---|
| `backbone` | Pure Janus sampling. Observe and log the existing Inchworm trigger without changing tokens or calling extra model forwards. |
| `retry_guard` | Save the original window/cache; regenerate from slow through fast once, including the first token. Adopt only if its window mean entropy is strictly lower; ties keep original. |
| `search_mean` | Up to 4 highest-entropy positions, 2 highest-probability non-original alternative tokens per position. Regenerate suffixes to fast and choose the lowest whole-window mean entropy across all candidates. |
| `search_lookahead` | Same position/alternative generation. As in the existing original Inchworm controller, keep the 2 lowest-mean candidates, then choose by 0.5 window mean + 0.5 next-token predictive entropy. At the final image boundary use mean alone; do not generate an out-of-image lookahead. |

Search policies do not include original-path guard, adaptive temperature or
high-G positions. Each position branches independently, not as a Cartesian
product. Candidate window means include unchanged tokens before the branch site.
The branch-site predictive entropy is unchanged by selecting a different token.
Ties between candidates use earliest candidate ID. Lookahead distributions are
evaluated without drawing a token; the winning prediction is reused next step.

All policies use Janus-Pro-1B, CFG=5, temperature=1, BF16, no TF32, 576 image
tokens and 384px resolution. Trigger defaults are warmup=16, window maximum=12,
reference length=16, shift quantile=0.9, no check cap. Main seeds are
`42 + 4*original_prompt_id + sample_id`; branch generators use seed+2**63.
These independent streams avoid consuming main RNG draws in search. After a
policy adopts an edit, future contexts and window boundaries may differ.
Compare quality against the backbone generated in THIS run; matching the old
benchmark scope does not promise identical numerical scores across protocols.

## Submit

```bash
export CONFIG_FILE=/absolute/path/to/existing/configs/local.sh
export ASSETS_ROOT=/absolute/path/to/existing/assets-checkout
export FULL_POLICY_ROOT=/absolute/writable/project/path/to/new-results
export FULL_POLICY_CONCURRENT=8
bash scripts/submit_window_full_geneval.sh --check-only
bash scripts/submit_window_full_geneval.sh --submit
```

Defaults: 32 shards per policy, a SINGLE 128-task array capped at 8 concurrent
workers TOTAL across all four policies. Each worker requests 1 GPU, 4 CPUs,
64GB memory, 2 hours; it processes 17 or 18 prompts, 4 images each. GPUs do not
need to become available simultaneously. Resources come from local config.
Actual concurrency depends on scheduler/account limits. The cap is not a promise
of immediate allocation. `FULL_POLICY_SHARDS`, `FULL_POLICY_CONCURRENT`,
`FULL_POLICY_GENERATION_WALLTIME`, `FULL_POLICY_SCORE_WALLTIME` are overrides.

One 1-GPU score job waits on successful completion of the ENTIRE array, checks
coverage and source/config manifests, then scores all four policies with the
same existing GenEval detector/CLIP routines. Its default time limit is 2 hours.
The same upstream preflight is run in a separate process. Overall score is the
unweighted mean of the six task-category scores.

The journal blocks duplicate launches. If a generation shard fails, inspect the
logs and repair/resume it instead of blindly resubmitting the launcher. Valid
images with matching manifests, image hashes and trace hashes are resumable.

```bash
jobs=$(awk -F= '$1=="generation" || $1=="score" {print $2}' "$FULL_POLICY_ROOT/logs/submissions.txt" | paste -sd, -)
sacct -X -j "$jobs" --format=JobID%24,JobName%24,State%24,Elapsed,ExitCode
cat "$FULL_POLICY_ROOT/merged/evaluation/four_policy_comparison.json"
```

## Recorded data

- `merged/evaluation/four_policy_comparison.json`: all four full GenEval scores,
  six categories, score differences, average full-image entropy, mean checks,
  trigger position fraction, window coverage, adopted/kept/changed counts,
  original/selected window mean entropy; retry group additionally includes the
  retry window mean BEFORE selection. Window means are averaged over checks,
  not weighted by their token counts.
- `merged/evaluation/<policy>.jsonl`: per-image GenEval judgments.
- `shards/<policy>_<shard>/<prompt>/samples/<sample>.png`: complete images.
- `records/<sample>.json`: settings, seed, source hashes, runtime, checksums,
  per-image statistics. A receipt is written only after trace and image complete.
- `traces/<sample>.json.gz`: full final tokens/entropies and per-window original
  tokens/entropies, retry or all candidate tokens/entropies, selected token IDs,
  selected window mean, and lookahead/score for the finalist candidates.

Each trace event records `slow`, `fast`, `window_length`,
`trigger_position_1based` and `trigger_token_id`. `(slow, fast]` is the window in
one-based image positions. Trigger position fraction is checks/576; window
coverage fraction is sum of disjoint triggered window lengths/576. Trigger
boundaries are not proof that the last token alone caused the trigger.
Backbone records checks but makes zero edits. Only `retry_guard` records a
non-null `retry_mean_entropy`; all policies record `original_mean_entropy` and
`selected_mean_entropy`. A selected candidate can have identical tokens.

Results and logs must use a writable project location, not the nearly-full
scratch file quota. Merge links point into the SAME run's project shards. Back
up the whole run directory, not just `merged` links. Compressed traces reduce
storage but retain all measurements. No old results are overwritten or deleted.

Local tests cover backbone equivalence with trigger observation; guard-policy
equivalence to the earlier keep-lower controller; original Inchworm selector
equivalence; a case where lookahead chooses a higher window mean; no extra
lookahead token at the terminal boundary; strict tie handling; 128-task complete
coverage and metric aggregation. Actual GPU generation and scoring run on the
server, not in the local tests.
