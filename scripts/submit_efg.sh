#!/bin/bash
set -euo pipefail

case "${1:-}" in
calibrate|generate|score)
    # Slurm runs a spooled copy. Load code only from the submit checkout.
    phase="$1"
    source "${REPO_ROOT:?}/scripts/common.sh"
    job_tmp=$(mktemp -d /tmp/iw-efg.XXXXXXXX)
    trap 'rm -rf -- "$job_tmp"' EXIT
    export TMPDIR="$job_tmp" TMP="$job_tmp" TEMP="$job_tmp"
    export XDG_CACHE_HOME="$job_tmp" HF_HOME="$job_tmp/hf" TORCH_HOME="$job_tmp/torch"
    export HF_HUB_CACHE="$HF_HOME/hub" TRANSFORMERS_CACHE="$HF_HOME/transformers"
    export CUDA_CACHE_PATH="$job_tmp/cuda"
    python="$JANUS_PYTHON"
    index=0
    if [[ $phase == generate ]]; then index="${SLURM_ARRAY_TASK_ID:?}"; fi
    if [[ $phase == score ]]; then python="$GENEVAL_PYTHON"; fi
    "$python" -u run_window_full_geneval.py "$phase" --efg --root "$EFG_ASSETS" \
        --data-root "$DATA_ROOT" --run "$EFG_ROOT" --shards "$EFG_SHARDS" --task-index "$index" \
        --prior-four "$EFG_FOUR" --prior-d "$EFG_D"
    exit
    ;;
--check-only|--submit|--status) mode="$1" ;;
*) echo 'Use --check-only, --submit or --status' >&2; exit 2 ;;
esac
[[ $# == 1 ]]
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
base="$(dirname -- "$here")"
EFG_ROOT="${EFG_ROOT:-$base/janus_efg_20261215}"
journal="$EFG_ROOT/logs/submissions.txt"
if [[ $mode == --status ]]; then
    cat "$journal"
    jobs=$(awk -F= '$1 ~ /^(calibrate|generation|score)$/ {print $2}' "$journal" | paste -sd, -)
    if [[ -n $jobs ]]; then
        sacct -X -j "$jobs" -n -P --format=JobName%28,State%30 | sort | uniq -c
    fi
    for m in E_trigger F_margin G_both; do
        count=0
        for f in "$EFG_ROOT"/shards/"${m}_"*/completed.json; do
            if [[ -f $f ]]; then count=$((count+1)); fi
        done
        echo "$m completed shards: $count"
    done
    python - "$EFG_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
plan = root/'efg_plan.json'
if plan.is_file():
    print('Parameters:', json.loads(plan.read_text())['settings'])
report = root/'merged/evaluation/efg_comparison.json'
if report.is_file():
    print('method                checks   edits   edit%  window_H  image_H   GenEval    vs_D')
    for r in json.loads(report.read_text())['rows']:
        pct = r['edited_checks_pct']
        rate = '-' if pct is None else f'{pct:.2f}'
        print(f"{r['method']:21} {r['checks_per_image']:6.2f} {r['edits_per_image']:7.2f} {rate:>7} "
              f"{r['selected_window_H']:9.4f} {r['image_H']:8.4f} {r['GenEval_pct']:9.3f} "
              f"{r['pp_vs_search_mean_guard']:+7.3f}")
else:
    print('Comparison pending')
PY
    exit
fi

source "$here/scripts/common.sh"
CONFIG_FILE="$(realpath "$CONFIG_FILE")"
EFG_ASSETS="$(cd -- "${ASSETS_ROOT:-$base/inchworm}" && pwd -P)"
EFG_FOUR="$(cd -- "${EFG_FOUR:-$base/janus_full_policies_20261208}" && pwd -P)"
EFG_D="$(cd -- "${EFG_D:-$base/janus_experiment_d_20261215}" && pwd -P)"
EFG_SHARDS="${EFG_SHARDS:-32}"
workers="${EFG_CONCURRENT:-8}"
[[ "$EFG_SHARDS" =~ ^[1-9][0-9]{0,2}$ && "$workers" =~ ^[1-9][0-9]{0,2}$ ]]
(( EFG_SHARDS <= 553 && workers <= 3*EFG_SHARDS ))
mkdir -p "$EFG_ROOT"
EFG_ROOT="$(cd -- "$EFG_ROOT" && pwd -P)"
[[ "$EFG_ROOT" != "$EFG_FOUR" && "$EFG_ROOT" != "$EFG_D" ]]
journal="$EFG_ROOT/logs/submissions.txt"
if [[ -e $journal || -e $EFG_ROOT/shards || -e $EFG_ROOT/merged || -e $EFG_ROOT/efg_plan.json ]]; then
    echo "Existing EFG run. Use --status or set a new EFG_ROOT: $EFG_ROOT" >&2
    exit 1
fi
mkdir -p "$EFG_ROOT/logs"
test -x "$JANUS_PYTHON"
test -x "$GENEVAL_PYTHON"
test -f "$DATA_ROOT/models/Janus-Pro-1B/config.json"
test -f "$EFG_ASSETS/benchmarks/geneval/evaluation/evaluate_images.py"
"$JANUS_PYTHON" -c 'import sys,tempfile; tempfile.TemporaryFile(dir=sys.argv[1]).close()' "$EFG_ROOT/logs"
"$JANUS_PYTHON" run_window_full_geneval.py verify --efg --root "$EFG_ASSETS" \
    --data-root "$DATA_ROOT" --run "$EFG_ROOT" --prior-four "$EFG_FOUR" --prior-d "$EFG_D"
export CONFIG_FILE REPO_ROOT EFG_ROOT EFG_SHARDS EFG_ASSETS EFG_FOUR EFG_D
script=scripts/submit_efg.sh
common=(--nodes=1 --ntasks=1 --export=ALL "--chdir=$REPO_ROOT")
if [[ -n ${ACCOUNT:-} ]]; then common+=("--account=$ACCOUNT"); fi
if [[ -n ${QOS:-} ]]; then common+=("--qos=$QOS"); fi
gpu=("${common[@]}" "--cpus-per-task=${CPUS_PER_TASK:-4}" "--mem=${MEMORY:-64G}" "--gres=${GPU_REQUEST:-gpu:1}")
if [[ -n ${PARTITION:-} ]]; then gpu+=("--partition=$PARTITION"); fi
cal=("${common[@]}" "--partition=${EFG_CPU_PARTITION:-cpu-small}" --cpus-per-task=2 --mem=8G
     --time=01:00:00 --job-name=janus_efg_cal
     "--output=$EFG_ROOT/logs/calibrate_%j.out" "--error=$EFG_ROOT/logs/calibrate_%j.err")
gen=("${gpu[@]}" "--time=${EFG_GEN_TIME:-02:00:00}" --job-name=janus_efg_gen
     "--array=0-$((3*EFG_SHARDS-1))%$workers"
     "--output=$EFG_ROOT/logs/generate_%A_%a.out" "--error=$EFG_ROOT/logs/generate_%A_%a.err")
score=("${gpu[@]}" "--time=${EFG_SCORE_TIME:-02:30:00}" --job-name=janus_efg_score
       "--output=$EFG_ROOT/logs/score_%j.out" "--error=$EFG_ROOT/logs/score_%j.err")
echo "3 x 2212 images, $((3*EFG_SHARDS)) shards, generation GPU cap $workers"
if [[ $mode == --check-only ]]; then
    sbatch --test-only "${cal[@]}" "$script" calibrate
    sbatch --test-only "${gen[@]}" "$script" generate
    sbatch --test-only "${score[@]}" "$script" score
    echo 'CHECK_ONLY_OK: no jobs submitted'
    exit
fi
(set -o noclobber; printf 'results=%s\nshards_per_policy=%s\n' "$EFG_ROOT" "$EFG_SHARDS" > "$journal")
submit_stage() {
    local name="$1"
    shift
    job_id=$(sbatch --parsable "$@")
    job_id="${job_id%%;*}"
    [[ $job_id =~ ^[0-9]+$ ]]
    printf '%s=%s\n' "$name" "$job_id" | tee -a "$journal"
}
submit_stage calibrate "${cal[@]}" "$script" calibrate
submit_stage generation "${gen[@]}" "--dependency=afterok:$job_id" "$script" generate
submit_stage score "${score[@]}" "--dependency=afterok:$job_id" "$script" score
printf 'report=%s/merged/evaluation/efg_comparison.json\n' "$EFG_ROOT" | tee -a "$journal"
