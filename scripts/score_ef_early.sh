#!/bin/bash
# Run from the original EFG checkout. No checkout changes or generation jobs.
set -euo pipefail
mode="${1:-}"
if [[ $mode == worker ]]; then
    cd "${EF_CODE:?}"
else
    EF_CODE="$(pwd -P)"
    base="$(dirname "$EF_CODE")"
    EF_RUN="${EFG_ROOT:-$base/janus_efg_20261215}"
    EF_RUN="$(cd "$EF_RUN" && pwd -P)"
    EF_OUT="$EF_RUN/early_ef"
    if [[ $mode == --status ]]; then
        if [[ -s $EF_OUT/job.txt ]]; then
            job=$(head -n 1 "$EF_OUT/job.txt")
            sacct -X -j "${job%%;*}" --format=JobID%22,State%24,Elapsed,ExitCode || true
        fi
        python - "$EF_RUN" "$EF_OUT" <<'PY'
import json, sys
from pathlib import Path
run, out = map(Path, sys.argv[1:])
prior = json.loads((run/'efg_plan.json').read_text())['previous']
for m in ['E_trigger','F_margin']:
    result = next((p for folder in [out, run/'merged'] for kind in ['metrics','summary']
                   if (p := folder/'evaluation'/f'{m}.{kind}.json').is_file()), None)
    if result is None:
        print(m, 'pending')
        continue
    r = json.loads(result.read_text())
    if not r['formal_complete_benchmark'] or (r['prompts'],r['images']) != (553,2212):
        raise ValueError('Incomplete evaluation')
    print(m, result, flush=True)
    print(f"GenEval {100*r['overall']:.3f}   vs D {100*(r['overall']-prior['search_mean_guard']['overall']):+.3f} pp"
          f"   vs retry {100*(r['overall']-prior['retry_guard']['overall']):+.3f} pp")
    print('Task scores (%)', {k:round(100*v,3) for k,v in r['task_scores'].items()})
    if 'mean_checks_per_image' in r:
        for k in ('mean_checks_per_image','mean_edits_per_image','acceptance_rate_percent',
                  'original_window_mean_entropy','selected_window_mean_entropy','mean_final_image_entropy'):
            print(k, r[k])
    else:
        print('Summary available. Final metrics may still be in progress.')
PY
        exit
    fi
    [[ $mode == --submit || $mode == --check-only ]] || { echo 'Use --submit, --check-only or --status'; exit 2; }
    CONFIG_FILE="${CONFIG_FILE:-$base/inchworm_score_fix_20261116/configs/local.sh}"
    CONFIG_FILE="$(realpath "$CONFIG_FILE")"
    EF_ASSETS="$(cd "${ASSETS_ROOT:-$base/inchworm}" && pwd -P)"
fi
source "$EF_CODE/scripts/common.sh"
if [[ $mode != worker ]]; then
    test -x "$GENEVAL_PYTHON"
    test -f "$EF_ASSETS/benchmarks/geneval/evaluation/evaluate_images.py"
    test -f "$EF_RUN/efg_plan.json"
    mkdir -p "$EF_OUT/logs"
    if [[ -e $EF_OUT/job.txt ]]; then
        echo "Early submission already recorded in $EF_OUT/job.txt. Use --status." >&2
        exit 1
    fi
    export EF_CODE EF_RUN EF_OUT EF_ASSETS CONFIG_FILE
    indices=()
    for i in 0 1; do
        method=E_trigger
        if [[ $i == 1 ]]; then method=F_margin; fi
        if [[ -s $EF_RUN/merged/evaluation/$method.summary.json || -s $EF_OUT/evaluation/$method.metrics.json ]]; then
            echo "$method already scored"
            continue
        fi
        for ((s=0; s<32; s++)); do
            marker="$EF_RUN/shards/${method}_${s}/completed.json"
            [[ -s $marker ]] || { echo "Missing $marker" >&2; exit 1; }
        done
        indices+=("$i")
    done
    if (( ${#indices[@]} == 0 )); then echo 'Results already available. Use --status.'; exit; fi
    ids=$(IFS=,; echo "${indices[*]}")
    resources=(--nodes=1 --ntasks=1 --job-name=janus_early_ef --time=01:30:00
        "--array=$ids" "--cpus-per-task=${CPUS_PER_TASK:-4}" "--mem=${MEMORY:-64G}"
        "--gres=${GPU_REQUEST:-gpu:1}" --export=ALL "--chdir=$EF_CODE"
        "--output=$EF_OUT/logs/score_%A_%a.out" "--error=$EF_OUT/logs/score_%A_%a.err")
    if [[ -n ${ACCOUNT:-} ]]; then resources+=("--account=$ACCOUNT"); fi
    if [[ -n ${QOS:-} ]]; then resources+=("--qos=$QOS"); fi
    if [[ -n ${PARTITION:-} ]]; then resources+=("--partition=$PARTITION"); fi
    if [[ $mode == --check-only ]]; then
        sbatch --test-only "${resources[@]}" "$0" worker
        exit
    fi
    (set -o noclobber; : > "$EF_OUT/job.txt")
    if ! job=$(sbatch --parsable "${resources[@]}" "$0" worker); then
        echo "Submission failed. Check squeue before retrying." >&2
        exit 1
    fi
    printf '%s\n' "$job" > "$EF_OUT/job.txt"
    echo "early_ef_score=${job%%;*} tasks=$ids (0=E, 1=F)"
    echo "results=$EF_OUT/evaluation"
    exit
fi

case "${SLURM_ARRAY_TASK_ID:?}" in
0) method=E_trigger ;;
1) method=F_margin ;;
*) exit 2 ;;
esac
if [[ -s $EF_RUN/merged/evaluation/$method.summary.json || -s $EF_OUT/evaluation/$method.metrics.json ]]; then
    echo "$method already scored. Use --status."
    exit
fi
job_tmp=$(mktemp -d /tmp/iw-ef.XXXXXXXX)
trap 'rm -rf -- "$job_tmp"' EXIT
export TMPDIR="$job_tmp" TMP="$job_tmp" TEMP="$job_tmp"
export XDG_CACHE_HOME="$job_tmp" HF_HOME="$job_tmp/hf" TORCH_HOME="$job_tmp/torch"
export HF_HUB_CACHE="$HF_HOME/hub" TRANSFORMERS_CACHE="$HF_HOME/transformers" CUDA_CACHE_PATH="$job_tmp/cuda"
"$GENEVAL_PYTHON" -u - "$EF_ASSETS" "$DATA_ROOT" "$EF_RUN" "$EF_OUT" "$method" <<'PY'
import json, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
import efg, evaluate_benchmark
from run_window_full_geneval import shared_spec, experiment_d_metrics
from merge_full import merge
from protocol import atomic_json, paths, seed_for, sha

root, data, run, out = map(Path, sys.argv[1:5])
m = sys.argv[5]
args = SimpleNamespace(root=root, shards=32, experiment_d=False, efg=True)
plan = args.plan = efg.load_plan(run, shared_spec(args))
args.plan_hash = sha(run/'efg_plan.json')
expected = dict(shared_spec(args, m), method=m)
merge(root, run, m, args.shards, out)
if efg.read(out/f'{m}.coverage.json')['specification'] != expected:
    raise ValueError('Generated data and current settings differ')
receipts = []
for i in range(553):
    for j in range(4):
        rec = efg.read(paths(out, m, i, j)[1])
        trace = out/m/f'{i:05d}'/'traces'/f'{j:04d}.json.gz'
        if rec['method'] != m or rec['seed'] != seed_for(i,j) or rec['trace_sha256'] != sha(trace):
            raise ValueError(f'Invalid trace for {m} {i} {j}')
        receipts.append(rec)
stats = experiment_d_metrics(receipts)
print('EF_GENERATION_METRICS', m, json.dumps(stats), flush=True)
cmd = ['--root', str(root), '--scratch', str(data), '--out', str(out), '--scope', 'full', '--stage']
subprocess.run([sys.executable, 'evaluate_benchmark.py', *cmd, 'preflight'], check=True)
evaluate_benchmark.METHODS = [m]
sys.argv = ['evaluate_benchmark.py', *cmd, 'evaluate']
evaluate_benchmark.main()
summary = efg.read(out/'evaluation'/f'{m}.summary.json')
result = dict(summary, **stats, **plan['settings'][m], method=m, model=expected['model'],
              geneval_percent=100*summary['overall'], plan_sha256=args.plan_hash)
efg.check_full(result)
atomic_json(out/'evaluation'/f'{m}.metrics.json', result)
print('EARLY_EF_FULL_OK', m, result['geneval_percent'])
PY
