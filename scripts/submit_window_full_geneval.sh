#!/bin/bash
set -euo pipefail

policy_args=()
policy_count=4
job_prefix=janus_four
report=four_policy_comparison.json
if [[ $# -eq 2 && $2 == --experiment-d ]]; then
    policy_args=(--experiment-d)
    policy_count=1
    job_prefix=janus_d
    report=experiment_d.json
elif [[ $# -ne 1 ]]; then
    echo 'Use --check-only or --submit, optionally followed by --experiment-d' >&2
    exit 2
fi

case "${1:-}" in
generate|score)
    phase="$1"
    source "${REPO_ROOT:?Set by launcher}/scripts/common.sh"
    job_tmp=$(mktemp -d /tmp/iw-retry-eval.XXXXXXXX)
    trap 'rm -rf -- "$job_tmp"' EXIT
    export TMPDIR="$job_tmp" TMP="$job_tmp" TEMP="$job_tmp"
    export XDG_CACHE_HOME="$job_tmp" HF_HOME="$job_tmp/hf" TORCH_HOME="$job_tmp/torch"
    export HF_HUB_CACHE="$HF_HOME/hub" TRANSFORMERS_CACHE="$HF_HOME/transformers"
    export CUDA_CACHE_PATH="$job_tmp/cuda"
    python="$GENEVAL_PYTHON"
    index=0
    if [ "$phase" = generate ]; then
        python="$JANUS_PYTHON"
        index="${SLURM_ARRAY_TASK_ID:?Requires an array allocation}"
    fi
    "$python" -u run_window_full_geneval.py "$phase" \
        --root "$ASSETS_ROOT" --data-root "$DATA_ROOT" --run "$FULL_POLICY_ROOT" \
        --shards "$FULL_POLICY_SHARDS" --task-index "$index" "${policy_args[@]}"
    exit
    ;;
--check-only|--submit) mode="$1" ;;
*) echo "Use --check-only or --submit" >&2; exit 2 ;;
esac

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
: "${ASSETS_ROOT:?Set the existing GenEval assets checkout}"
if (( policy_count == 1 )); then
    FULL_POLICY_ROOT="${EXPERIMENT_D_ROOT:?Set a separate writable Experiment D result directory}"
fi
: "${FULL_POLICY_ROOT:?Set the writable benchmark result directory}"
ASSETS_ROOT="$(cd -- "$ASSETS_ROOT" && pwd -P)"
test -x "$JANUS_PYTHON"
test -x "$GENEVAL_PYTHON"
test -f "$DATA_ROOT/models/Janus-Pro-1B/config.json"
test -f "$ASSETS_ROOT/benchmarks/geneval/evaluation/evaluate_images.py"
test -f "$ASSETS_ROOT/benchmarks/setup_records/model_revisions_v1.json"
"$JANUS_PYTHON" -c 'import sys; from pathlib import Path; from protocol import load_prompts; rows=load_prompts(Path(sys.argv[1])); print("FULL_PROMPTS_OK",len(rows),"images_per_strategy=2212 total="+str(2212*int(sys.argv[2])))' \
    "$ASSETS_ROOT/benchmarks/geneval/prompts/evaluation_metadata.jsonl" "$policy_count"

FULL_POLICY_SHARDS="${FULL_POLICY_SHARDS:-32}"
workers="${FULL_POLICY_CONCURRENT:-8}"
[[ "$FULL_POLICY_SHARDS" =~ ^[1-9][0-9]{0,2}$ && "$workers" =~ ^[1-9][0-9]{0,2}$ ]]
(( FULL_POLICY_SHARDS <= 553 && workers <= policy_count*FULL_POLICY_SHARDS ))
mkdir -p "$FULL_POLICY_ROOT/logs"
FULL_POLICY_ROOT="$(cd -- "$FULL_POLICY_ROOT" && pwd -P)"
"$JANUS_PYTHON" -c 'import sys,tempfile; tempfile.TemporaryFile(dir=sys.argv[1]).close(); print("FULL_POLICY_WRITE_OK")' "$FULL_POLICY_ROOT/logs"
export REPO_ROOT CONFIG_FILE ASSETS_ROOT FULL_POLICY_ROOT FULL_POLICY_SHARDS

script=scripts/submit_window_full_geneval.sh
resources=(--nodes=1 --ntasks=1 "--cpus-per-task=${CPUS_PER_TASK:-4}" "--mem=${MEMORY:-64G}"
    "--gres=${GPU_REQUEST:-gpu:1}" --export=ALL "--chdir=$REPO_ROOT")
if [ -n "${ACCOUNT:-}" ]; then resources+=("--account=$ACCOUNT"); fi
if [ -n "${QOS:-}" ]; then resources+=("--qos=$QOS"); fi
if [ -n "${PARTITION:-}" ]; then resources+=("--partition=$PARTITION"); fi
generation_args=("--time=${FULL_POLICY_GENERATION_WALLTIME:-02:00:00}"
    "--array=0-$((policy_count*FULL_POLICY_SHARDS-1))%$workers" "--job-name=${job_prefix}_gen"
    "--output=$FULL_POLICY_ROOT/logs/generate_%A_%a.out"
    "--error=$FULL_POLICY_ROOT/logs/generate_%A_%a.err")
score_args=("--time=${FULL_POLICY_SCORE_WALLTIME:-02:00:00}" "--job-name=${job_prefix}_score"
    "--output=$FULL_POLICY_ROOT/logs/score_%j.out"
    "--error=$FULL_POLICY_ROOT/logs/score_%j.err")

if [ "$mode" = --check-only ]; then
    sbatch --test-only "${resources[@]}" "${generation_args[@]}" "$script" generate "${policy_args[@]}"
    sbatch --test-only "${resources[@]}" "${score_args[@]}" "$script" score "${policy_args[@]}"
    echo 'CHECK_ONLY_OK: no jobs submitted'
    exit
fi

journal="$FULL_POLICY_ROOT/logs/submissions.txt"
if [ -e "$journal" ]; then
    echo "Existing submission journal: $journal" >&2
    exit 1
fi
(set -o noclobber; printf 'results=%s\n' "$FULL_POLICY_ROOT" > "$journal")
generation=$(sbatch --parsable "${resources[@]}" "${generation_args[@]}" "$script" generate "${policy_args[@]}")
generation="${generation%%;*}"
[[ "$generation" =~ ^[0-9]+$ ]]
printf 'generation=%s\n' "$generation" | tee -a "$journal"
score=$(sbatch --parsable "${resources[@]}" "${score_args[@]}" \
    "--dependency=afterok:$generation" "$script" score "${policy_args[@]}")
score="${score%%;*}"
[[ "$score" =~ ^[0-9]+$ ]]
printf 'score=%s\n' "$score" | tee -a "$journal"
printf 'report=%s/merged/evaluation/%s\n' "$FULL_POLICY_ROOT" "$report"

echo "Global generation GPU concurrency cap: $workers; score starts after all generation succeeds."
