#!/bin/bash
set -euo pipefail
if [ "${1:-}" = --worker ]; then
    source "${REPO_ROOT:?}/scripts/common.sh"
    job_tmp=$(mktemp -d /tmp/iw-shadow.XXXXXXXX)
    trap 'rm -rf -- "$job_tmp"' EXIT
    export TMPDIR="$job_tmp" TEMP="$job_tmp" TMP="$job_tmp"
    export XDG_CACHE_HOME="$job_tmp" HF_HOME="$job_tmp/hf" TORCH_HOME="$job_tmp/torch"
    export HF_HUB_CACHE="$HF_HOME/hub" TRANSFORMERS_CACHE="$HF_HOME/transformers"
    export CUDA_CACHE_PATH="$job_tmp/cuda"
    "$JANUS_PYTHON" -u run_window_shadow.py --data-root "$DATA_ROOT" \
        --prompts "$SHADOW_PROMPTS" --out "$SHADOW_ROOT" \
        --shard "${SLURM_ARRAY_TASK_ID:?}" --shards 4
    exit
fi

case "${1:-}" in --check-only|--submit) mode="$1" ;; *) echo 'Use --check-only or --submit'; exit 2 ;; esac
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
: "${SHADOW_ROOT:?Set an absolute writable result directory}"
: "${ASSETS_ROOT:?Set the project assets root}"
SHADOW_PROMPTS="$ASSETS_ROOT/benchmarks/geneval/prompts/evaluation_metadata.jsonl"
test -x "$JANUS_PYTHON"
test -f "$DATA_ROOT/models/Janus-Pro-1B/config.json"
"$JANUS_PYTHON" -c 'import sys; from run_window_shadow import select_prompts; print("DISTINCT_PROMPTS_OK",len(select_prompts(sys.argv[1])))' "$SHADOW_PROMPTS"
mkdir -p "$SHADOW_ROOT/logs"
SHADOW_ROOT="$(cd -- "$SHADOW_ROOT" && pwd)"
"$JANUS_PYTHON" -c 'import sys,tempfile; tempfile.TemporaryFile(dir=sys.argv[1]).close(); print("SHADOW_OUTPUT_WRITE_OK")' "$SHADOW_ROOT/logs"
export REPO_ROOT CONFIG_FILE SHADOW_ROOT SHADOW_PROMPTS
resources=(--nodes=1 --ntasks=1 "--cpus-per-task=${CPUS_PER_TASK:-4}" "--mem=${MEMORY:-64G}"
    "--time=${SHADOW_WALLTIME:-02:00:00}" "--gres=${GPU_REQUEST:-gpu:1}" --array=0-3%2)
if [ -n "${ACCOUNT:-}" ]; then resources+=("--account=$ACCOUNT"); fi
if [ -n "${QOS:-}" ]; then resources+=("--qos=$QOS"); fi
if [ -n "${PARTITION:-}" ]; then resources+=("--partition=$PARTITION"); fi
if [ "$mode" = --check-only ]; then
    sbatch --test-only "${resources[@]}" --export=ALL scripts/submit_window_shadow.sh --worker
    echo 'CHECK_ONLY_OK: no jobs submitted'
    exit
fi
journal="$SHADOW_ROOT/logs/submissions.txt"
if ! (set -o noclobber; printf 'Submitting; inspect before retrying\n' > "$journal") 2>/dev/null; then
    echo "Existing journal: $journal; inspect that job first" >&2
    exit 1
fi
job=$(sbatch --parsable "${resources[@]}" --export=ALL --job-name=janus_shadow100 \
    --chdir="$REPO_ROOT" --output="$SHADOW_ROOT/logs/shadow_%A_%a.out" \
    --error="$SHADOW_ROOT/logs/shadow_%A_%a.err" scripts/submit_window_shadow.sh --worker)
printf 'generation=%s\nresults=%s\n' "${job%%;*}" "$SHADOW_ROOT" | tee "$journal"
echo '4 shards, 25 images each; at most 2 GPUs. Summarize after completion with run_window_shadow.py --summarize.'
