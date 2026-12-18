# Stage 1 at 256 pixels

Run these two full GenEval methods using the existing clean installation. The launcher reads the official [Stage 1 checkpoint](https://huggingface.co/peizesun/llamagen_t2i/blob/main/t2i_XL_stage1_256.pt) from its previous location and verifies its SHA-256 before requesting GPUs.

Place the checkout next to the following directories.

- `llamagen_repro_20261117/models/t2i_XL_stage1_256.pt` contains the Stage 1 weights.
- `llamagen512_clean_20261217/` supplies Python, upstream source, the VQ decoder, FLAN-T5-XL and installation records. The 512 metadata identifies the original installation. The Stage 2 checkpoint is skipped.
- `inchworm/benchmarks/` supplies GenEval and mmdetection.

Set the account and the data root with the existing GenEval evaluation environment and detector weights. These settings are only needed for submission and recovery.

```bash
export LLAMA_ACCOUNT='your-slurm-account'
export LLAMA_SCORE_DATA='/path/to/inchworm-data'
bash llama256_submit.sh --submit
bash llama256_submit.sh --status
```

Both methods run 553 prompts with four matched seeds each. The latent grid is 16 by 16, producing 256 image tokens. The native sampler uses 16 shards and at most two GPUs. G uses 48 shards and at most six GPUs. Each method triggers its own score job. Outputs go to `../llama256_pair_results_20261218/merged/evaluation/comparison.json`.

G keeps the Janus settings of 0.91 for the shift quantile and 0.12140592300530617 for the minimum mean entropy decrease. The score difference is G minus native in percentage points. Comparing the runs at 256 and 512 changes the training stage and resolution together.

For interrupted runs, inspect the logs first. Once all related jobs have exited, `bash llama256_submit.sh --resume` resubmits only missing shards and scoring stages with the same settings.
