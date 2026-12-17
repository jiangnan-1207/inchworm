# Paired LlamaGen-XL 512 GenEval run

This launcher uses a preinstalled, clean stage-2 deployment and an existing GenEval installation. It schedules full generation and scoring directly. It does not run the 256 demo or reinstall the models.

Place the checkout alongside these two directories under the same project folder.

- `llamagen512_clean_20261217/` contains `env/bin/python`, `source/`, `models/`, `asset_manifest.json`, `environment.freeze.txt` and `setup_complete.json`.
- `inchworm/benchmarks/` contains the original GenEval prompts, evaluator and mmdetection configs.

Set the Slurm account and the location of the existing GenEval data in your shell. The data directory contains `models/GenEval/` and `envs/geneval-v1/bin/python`. Set `LLAMA_SCORE_PYTHON` separately if needed. The default partition is gpu-l40s with QoS inferno.

```bash
export LLAMA_ACCOUNT='your-slurm-account'
export LLAMA_SCORE_DATA='/path/to/inchworm-data'
bash llama512_submit.sh --submit
bash llama512_submit.sh --status
```

Each method uses the same 553 prompts, four images per prompt, and matching seeds. Native uses 32 shards with up to two concurrent GPUs. G uses 96 shards with up to six. Each method's scoring job depends only on its own generation array.

G uses the Janus G settings unchanged. It checks windows with shift quantile 0.91, searches up to four sites with two alternatives each and accepts the best candidate only when the window mean entropy drops by more than 0.12140592300530617. Fractions use 1,024 image tokens. A zero check count gives an undefined acceptance rate.

The output folder is `../llama512_pair_results_20261217/`. Individual reports and `comparison.json` are in `merged/evaluation/`. The difference is G minus native in percentage points. Review images and task scores before interpreting alignment.

After a failed run, inspect the logs. Once all related jobs have left the queue, use the same configuration and `bash llama512_submit.sh --resume` to submit missing shards and scoring jobs. Keep code and inputs unchanged during a run.
