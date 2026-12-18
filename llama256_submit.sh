#!/bin/bash
set -euo pipefail
mode=${1:-}
case "$mode" in
  generate|score)
    cd "${LG_CODE:?}"
    method="${2:?}"
    n="${3:?}"
    tmp=$(mktemp -d /tmp/lg256.XXXXXXXX)
    trap 'rm -rf -- "$tmp"' EXIT
    export TMPDIR="$tmp" TMP="$tmp" TEMP="$tmp" HF_HOME="$tmp/hf" HF_HUB_CACHE="$tmp/hf/hub"
    export TORCH_HOME="$tmp/torch" XDG_CACHE_HOME="$tmp/cache" CUDA_CACHE_PATH="$tmp/cuda"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    unset PYTHONPATH PYTHONHOME TRANSFORMERS_CACHE
    py="$LG_CLEAN/env/bin/python"
    if [[ $mode == score ]]; then py="$LG_EVAL"; fi
    "$py" -B -u run_llama256_g.py "$mode" --clean "$LG_CLEAN" --assets "$LG_ASSETS" \
        --data "$LG_DATA" --run "$LG_RUN" --method "$method" --shards "$n" --index "${SLURM_ARRAY_TASK_ID:-0}"
    exit 0 ;;
  --submit|--status|--resume) ;;
  *) echo 'Use --submit, --status or --resume'; exit 2 ;;
esac
LG_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$LG_CODE"
base=$(dirname "$LG_CODE")
LG_RUN="$base/llama256_pair_results_20261218"
LG_CLEAN="$base/llamagen512_clean_20261217"
LG_ASSETS="$base/inchworm"
LG_DATA="${LLAMA_SCORE_DATA:-${DATA_ROOT:-}}"
LG_EVAL="${LLAMA_SCORE_PYTHON:-$LG_DATA/envs/geneval-v1/bin/python}"
export LG_CODE LG_RUN LG_CLEAN LG_ASSETS LG_DATA LG_EVAL
journal="$LG_RUN/logs/submissions.txt"
report="$LG_RUN/merged/evaluation"
methods=(llama256_native llama256_G)
counts=(16 48)
caps=(2 6)
limits=(01:30:00 02:00:00)
if [[ $mode == --status ]]; then
    if [[ ! -f $journal ]]; then echo "No jobs recorded at $journal"; exit 1; fi
    cat "$journal"
    jobs=$(awk -F= '$2 ~ /^[0-9]+$/ {print $2}' "$journal" | paste -sd, -)
    if [[ -n $jobs ]]; then
        sacct -X -j "$jobs" -n -P --format=JobName%32,State%30 | sort | uniq -c || true
    fi
    for i in 0 1; do
        m=${methods[i]}
        done_count=0
        for f in "$LG_RUN"/shards/"${m}_"*/completed.json; do
            if [[ -s $f ]]; then done_count=$((done_count+1)); fi
        done
        echo "$m finished shards: $done_count/${counts[i]}"
    done
    "$LG_CLEAN/env/bin/python" -B - "$report" <<'PY'
import json,sys
from pathlib import Path
from run_llama256_g import compare,NATIVE,G
d=Path(sys.argv[1])
if not (d/'comparison.json').exists():
    compare(d)
for m in (NATIVE,G):
    p=d/f'{m}.metrics.json'
    if p.is_file():
        r=json.loads(p.read_text())
        print(m, 'GenEval %.3f%%'%(100*r['overall']), 'images', r['images'])
        print('Task scores (%)', {k:round(v*100,3) for k,v in r['task_scores'].items()})
        for k in ('mean_checks_per_image','mean_edits_per_image','acceptance_rate_percent',
                  'original_window_mean_entropy','selected_window_mean_entropy','mean_final_image_entropy'):
            print(k, r[k] if r[k] is not None else 'N/A')
if (d/'comparison.json').is_file():
    print('G minus native: %+.3f pp'%json.loads((d/'comparison.json').read_text())['delta_percentage_points'])
    print(d/'comparison.json')
PY
    exit 0
fi
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
: "${LG_DATA:?Set LLAMA_SCORE_DATA to the GenEval data directory}"
: "${LLAMA_ACCOUNT:?Set LLAMA_ACCOUNT to your Slurm account}"
if [[ ! -x $LG_EVAL ]]; then echo "Missing GenEval interpreter $LG_EVAL"; exit 1; fi
if [[ $mode == --submit && -e $LG_RUN ]]; then
    echo 'Existing run. Use --status to inspect it.'
    exit 1
fi
stamp_file=$(mktemp "$base/.lg256_stamp.XXXXXXXX")
trap 'rm -f -- "$stamp_file" "$stamp_file.part"' EXIT
"$LG_CLEAN/env/bin/python" -B run_llama256_g.py inputs --clean "$LG_CLEAN" --assets "$LG_ASSETS" --data "$LG_DATA" --run "$LG_RUN" --stamp-file "$stamp_file"
test -s "$stamp_file"
if [[ $mode == --submit ]]; then
    if ! mkdir "$LG_RUN"; then echo 'Refusing duplicate submission. Use --status.'; exit 1; fi
    mkdir "$LG_RUN/logs"
    echo "results=$LG_RUN" > "$journal"
else
    test -f "$journal"
fi
mkdir "$LG_RUN/submitting" || exit 1
trap 'rmdir "$LG_RUN/submitting"; rm -f -- "$stamp_file" "$stamp_file.part"' EXIT
if [[ $mode == --resume ]]; then
    jobs=$(awk -F= '$2 ~ /^[0-9]+$/ {print $2}' "$journal" | paste -sd, -)
    if [[ -n $jobs ]]; then
        active=$(squeue -h -u "$USER" -o '%F' | awk -v ids=",$jobs," 'index(ids, "," $1 ",")')
        if [[ -n $active ]]; then echo "Jobs still queued: $active. Use --status."; exit 1; fi
    fi
fi
mv "$stamp_file" "$LG_RUN/verified_stage1.json"
common=(--parsable --export=ALL "--chdir=$LG_CODE" "--account=$LLAMA_ACCOUNT"
    "--qos=${LLAMA_QOS:-inferno}" --partition=gpu-l40s --nodes=1 --ntasks=1 --gres=gpu:l40s:1
    --cpus-per-task=4 --mem=64G)
submit_stage() {
    local label="$1"
    shift
    response=$(sbatch "${common[@]}" "$@")
    id="${response%%;*}"
    [[ $id =~ ^[0-9]+$ ]]
    printf '%s=%s\n' "$label" "$id" | tee -a "$journal"
}
for i in 0 1; do
    m=${methods[i]}
    n=${counts[i]}
    if [[ -s $report/$m.metrics.json ]]; then continue; fi
    dep=()
    todo=()
    for ((s=0;s<n;s++)); do
        if [[ ! -s $LG_RUN/shards/${m}_${s}/completed.json ]]; then todo+=("$s"); fi
    done
    if (( ${#todo[@]} )); then
        indices=$(IFS=,; echo "${todo[*]}")
        if (( ${#todo[@]} == n )); then indices="0-$((n-1))"; fi
        submit_stage "${m}_generation" "--array=$indices%${caps[i]}" "--time=${limits[i]}" \
          "--job-name=${m}_gen" "--output=$LG_RUN/logs/${m}_%A_%a.out" "--error=$LG_RUN/logs/${m}_%A_%a.err" \
          llama256_submit.sh generate "$m" "$n"
        dep=("--dependency=afterok:$id" --kill-on-invalid-dep=yes)
    fi
    submit_stage "${m}_score" "${dep[@]}" --time=02:00:00 "--job-name=${m}_score" \
      "--output=$LG_RUN/logs/${m}_score_%j.out" "--error=$LG_RUN/logs/${m}_score_%j.err" \
      llama256_submit.sh score "$m" "$n"
done
echo "report=$report/comparison.json"
