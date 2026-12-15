# Experiment D – Janus-Pro-1B, guarded mean search

This is the full GenEval comparison with the original search_mean controller.
Only the final adoption rule changes. Select up to four highest-entropy sites,
try the top two nonoriginal tokens per site, resample suffixes, and compare
the minimum whole-window mean against the original mean. Keep the original
tokens, entropies and state on ties or losses. A one-token window always ties.
No lookahead, trigger tuning, change to history, or forced edit quota.

Use the same CONFIG_FILE and ASSETS_ROOT as the four-policy run. Set
EXPERIMENT_D_ROOT to a new writable project directory for all images and logs.
From the repo root, with the previously installed Janus and GenEval environments:

```bash
export FULL_POLICY_SHARDS=32 FULL_POLICY_CONCURRENT=8
bash scripts/submit_window_full_geneval.sh --check-only --experiment-d
bash scripts/submit_window_full_geneval.sh --submit --experiment-d
```

The second command submits only D (553 prompts × 4 images). Scoring waits for
all shards. Logs and job IDs are in logs/submissions.txt under EXPERIMENT_D_ROOT.
On success read merged/evaluation/experiment_d.json under that directory.

- mean_checks_per_image counts trigger events, including rejections.
- mean_edits_per_image counts windows with changed tokens.
- acceptance_rate_percent is 100 times all changed windows divided by all
  triggers (null when no triggers). ties_kept is a subset of kept_original.
- original_window_mean_entropy, best_candidate_window_mean_entropy and
  selected_window_mean_entropy weight each triggered window equally,
  including retained windows. mean_final_image_entropy averages all 576
  final positions per image and then all images. Entropies use natural logs.
- geneval_percent is 100 times overall. task_scores and overall are fractions.
  Windows may diverge across policies even with the same main and branch seeds.
