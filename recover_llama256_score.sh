#!/bin/bash
# Additive recovery for the existing 32-shard Stage-1 retry experiment.
set -euo pipefail
method=llama256_retry_guard
mode=${1:-}
case "$mode" in
  --submit|--status|--resume)
    script=$(realpath "${BASH_SOURCE[0]}")
    code=$(dirname "$script") ;;
  prepare|score)
    : "${SLURM_JOB_ID:?Requires Slurm}"
    code=${2:?} ;;
  *) echo 'Usage: bash recover_llama256_score.sh --submit | --status | --resume'; exit 2 ;;
esac
cd "$code"
base=$(dirname "$code")
run="$base/llama256_retry_results_v1"
assets="$base/inchworm"
clean="$base/llamagen512_clean_20261217"
root="$base/llama256_retry_evaluator_v1"
journal="$root/jobs.txt"
report="$run/merged/evaluation"
py="$root/env/bin/python"
original="$run/logs/submissions.txt"
if [[ $mode == --status ]]; then
    test -s "$journal" || { echo "No recovery jobs in $journal"; exit 1; }
    cat "$journal"
    ids=$(cut -d= -f2 "$journal" | paste -sd, -)
    sacct -X -j "$ids" --format=JobID,JobName%25,State%24,Elapsed,ExitCode || true
    if [[ -s "$root/generation_metrics.json" ]]; then cat "$root/generation_metrics.json"; fi
    if [[ -s "$report/$method.metrics.json" ]]; then
        "$clean/env/bin/python" -B -c 'import sys,pathlib,llama256_comparison as c; c.show(pathlib.Path(sys.argv[1]))' "$report"
    else
        for stage in prepare score; do
            last=$(awk -F= -v k="$stage" '$1==k {id=$2} END{print id}' "$journal")
            if [[ -n $last ]]; then
                for f in "$root/logs/${stage}_$last".{out,err}; do
                    if [[ -s $f ]]; then tail -v -n 12 "$f"; fi
                done
            fi
        done
    fi
    exit 0
fi
if [[ -s "$report/$method.metrics.json" ]]; then echo 'Metrics already exist. No work needed.'; exit 0; fi
test -s "$original"
for ((i=0;i<32;i++)); do
    [[ -s "$run/shards/${method}_$i/completed.json" ]] || { echo "Missing completed shard $i"; exit 1; }
done
if [[ $mode == --submit || $mode == --resume ]]; then
    : "${LLAMA_ACCOUNT:?Set LLAMA_ACCOUNT}"
    unset PYTHONPATH PYTHONHOME
    "$clean/env/bin/python" -I -B -c 'import sys,encodings,venv; assert sys.version_info[:2]==(3,10)'
    if [[ $mode == --submit ]]; then
        mkdir "$root" || { echo 'Existing recovery. Inspect --status first.'; exit 1; }
        mkdir "$root/logs"
        : > "$journal"
    else
        [[ -f $journal && -d $root/logs ]]
    fi
    mkdir "$root/submitting"
    trap 'rmdir "$root/submitting"' EXIT
    ids=$(awk -F= '$2~/^[0-9]+$/{print $2}' "$original" "$journal" | paste -sd, -)
    active=$(squeue -h -u "$USER" -o '%F' | awk -v ids=",$ids," 'index(ids, "," $1 ",")')
    if [[ -n $active ]]; then echo "Already active: $active"; exit 1; fi
    common=(--parsable --export=ALL --chdir="$code" --account="$LLAMA_ACCOUNT" --qos="${LLAMA_QOS:-inferno}"
            --nodes=1 --ntasks=1 --cpus-per-task=4 --time=02:00:00)
    submit() {
        local label=$1
        shift
        reply=$(sbatch "${common[@]}" "$@" --job-name="lg256_fix_$label" \
            --output="$root/logs/${label}_%j.out" --error="$root/logs/${label}_%j.err" \
            "$script" "$label" "$code")
        job=${reply%%;*}
        [[ $job =~ ^[0-9]+$ ]]
        printf '%s=%s\n' "$label" "$job" | tee -a "$journal"
    }
    dep=()
    if [[ ! -s "$root/ready" ]]; then
        submit prepare --partition=cpu-small --mem=32G
        dep=(--dependency="afterok:$job" --kill-on-invalid-dep=yes)
    fi
    submit score --partition=gpu-l40s --gres=gpu:l40s:1 --mem=64G "${dep[@]}"
    echo "report=$report/comparison.json"
    exit 0
fi

unset PYTHONHOME PYTHONPATH VIRTUAL_ENV TRANSFORMERS_CACHE PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
if [[ $mode == score ]]; then
    test -s "$root/ready"
    export LG_CODE="$code" LG_RUN="$run" LG_ASSETS="$assets" LG_CLEAN="$clean" LG_DATA="$root" LG_EVAL="$py"
    exec bash llama256_retry.sh score "$method" 32
fi

trap 'echo "PREPARE_FAILED at line $LINENO" >&2' ERR
tmp=$(mktemp -d /tmp/lg256fix.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR="$tmp" TMP="$tmp" TEMP="$tmp" XDG_CACHE_HOME="$tmp/cache" TORCH_HOME="$tmp/torch" HF_HOME="$tmp/hf"
export CUDA_VISIBLE_DEVICES=""
export PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL=https://pypi.org/simple PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=4 PIP_PROGRESS_BAR=off
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_TARGET PIP_PREFIX PIP_USER PIP_NO_INDEX PIP_CONSTRAINT
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
bench="$assets/benchmarks"
records="$bench/setup_records"
test "$(git -C "$bench/mmdetection" rev-parse HEAD)" = e9cae2d0787cd5c2fc6165a6061f92fa09e48fb1
test "$(git -C "$bench/geneval" rev-parse HEAD)" = af4902f24d3ca90ebbb446dd9891a59e0f82725f
"$clean/env/bin/python" -B -u - "$root" "$run" "$assets" "$clean" <<'PY'
import sys
from types import SimpleNamespace
from pathlib import Path
import run_llama256_g as g
root, run, assets, clean = map(Path, sys.argv[1:])
spec = g.shared(SimpleNamespace(method=g.RETRY, shards=32, clean=clean))
prompts = g.load_prompts(assets/'benchmarks/geneval/prompts/evaluation_metadata.jsonl')
receipts = []
for i in range(32):
    out = run/'shards'/f'{g.RETRY}_{i}'
    ids = list(range(i,553,32))
    if g.info(out/'run_spec.json') != dict(spec, shard_index=i,prompt_ids=ids):
        raise ValueError(f'Source/config mismatch at shard {i}')
    g.validate_outputs(out,g.RETRY,prompts,ids,4)
    for k in ids:
        for j in range(4):
            _,p = g.paths(out,g.RETRY,k,j)
            r = g.info(p)
            if r['method']!=g.RETRY or r['seed']!=g.seed_for(k,j) or r['trace_sha256']!=g.sha(p.with_suffix('.json.gz')):
                raise ValueError(f'Unexpected receipt {p}')
            receipts.append(r)
assert len(receipts)==2212
g.atomic_json(root/'generation_metrics.json',dict(images=len(receipts),**g.retry_metrics(receipts)))
print('GENERATION_VERIFIED',len(receipts))
PY

echo 'Creating an isolated Python 3.10 evaluator'
"$clean/env/bin/python" -I -m venv "$root/env"
export PATH="$root/env/bin:$PATH"
"$py" -I -m pip install pip==24.3.1 setuptools==69.5.1 wheel==0.45.1
# Use only plain version pins from the original installation, never environment paths.
pins="$root/constraints.txt"
cp "$records/geneval-v1.constraints.txt" "$pins"
if [[ -s "$records/geneval-v1.freeze.txt" ]]; then
    awk '/^[a-zA-Z0-9_.-]+==[a-zA-Z0-9_.+!-]+$/ {print}' "$records/geneval-v1.freeze.txt" >> "$pins"
fi
export PIP_CONSTRAINT="$pins"
"$py" -m pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
"$py" -m pip install --only-binary=:all: mmcv-full==1.7.2 \
    --find-links https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
"$py" -m pip install numpy==1.26.4 Pillow==9.5.0 opencv-python==4.8.1.78 \
    protobuf==3.20.3 yapf==0.40.1 pandas==1.5.3 scipy==1.10.1 matplotlib==3.7.5 \
    scikit-learn==1.3.2 pycocotools==2.0.7 terminaltables==3.1.10 open-clip-torch==2.20.0 \
    clip-benchmark==1.6.1 transformers==4.38.2 huggingface-hub==0.36.2 timm==0.9.2 \
    ftfy==6.1.1 sentencepiece==0.2.0 webdataset==0.2.86
# Load the same project checkout without writing into its editable install.
printf '%s\n' "$bench/mmdetection" > "$root/env/lib/python3.10/site-packages/bench_mmdet.pth"
"$py" -m pip check
"$py" -m pip freeze > "$root/recovery.freeze.txt"
"$py" -B -u - "$root" "$bench" "${LLAMA_SCORE_DATA:-}" <<'PY'
from pathlib import Path
import hashlib, json, os, shutil, sys
import torch, mmcv, mmdet, open_clip
from mmcv.ops import nms
from mmdet.apis import init_detector, inference_detector
from clip_benchmark.metrics import zeroshot_classification
root, bench = map(Path,sys.argv[1:3])
assert Path(sys.prefix).resolve() == root/'env'
assert (torch.__version__,mmcv.__version__,mmdet.__version__)==('2.0.0+cu118','1.7.2','2.28.2')
boxes=torch.tensor([[0.,0.,10.,10.],[1.,1.,11.,11.]])
assert nms(boxes,torch.tensor([.9,.8]),.5)[1].tolist()==[0]
cfg='mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco'
assert mmcv.Config.fromfile(str(bench/'mmdetection/configs/mask2former'/(cfg+'.py'))).model.type=='Mask2Former'
print('EVALUATOR_CPU_OK')
dst=root/'models/GenEval'
old=Path(sys.argv[3])/'models/GenEval' if sys.argv[3] else None
dst.mkdir(parents=True,exist_ok=True)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):
            h.update(block)
    return h.hexdigest()
def restore(rel,url,expected):
    target=dst/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.is_file() or not digest(target).startswith(expected):
        part=target.with_suffix('.partial')
        if old and (old/rel).is_file() and digest(old/rel).startswith(expected):
            shutil.copyfile(old/rel,part)
        else:
            torch.hub.download_url_to_file(url,str(part),hash_prefix=expected,progress=False)
        if not digest(part).startswith(expected):
            raise ValueError(f'Invalid weight {rel}')
        part.replace(target)
    return digest(target)
url='https://download.openmmlab.com/mmdetection/v2.0/mask2former/'+cfg+'/'+cfg+'_20220504_001756-743b7d99.pth'
expected='743b7d99'
if old and (old/'detector_receipt_v1.json').is_file():
    saved=json.loads((old/'detector_receipt_v1.json').read_text())['sha256']
    if len(saved)==64 and saved.startswith(expected):
        expected=saved
det=restore(cfg+'.pth',url,expected)
clip_url=open_clip.get_pretrained_cfg('ViT-L-14','openai')['url']
clip_hash=clip_url.split('/')[-2]
assert len(clip_hash)==64 and all(c in '0123456789abcdef' for c in clip_hash)
clip=restore('clip_cache/'+clip_url.split('/')[-1],clip_url,clip_hash)
model,_,_=open_clip.create_model_and_transforms('ViT-L-14',pretrained='openai',device='cpu',cache_dir=str(dst/'clip_cache'))
with torch.inference_mode():
    f=model.encode_text(open_clip.get_tokenizer('ViT-L-14')(['a red apple']))
assert f.shape==(1,768) and torch.isfinite(f).all()
(root/'ready.part').write_text(json.dumps(dict(detector=det,clip=clip,python=sys.version)))
(root/'ready.part').replace(root/'ready')
print('GENEVAL_RECOVERY_READY')
PY
