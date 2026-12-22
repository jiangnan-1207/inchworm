"""Stage-1 LlamaGen at 256px with the same full GenEval and G settings as Stage 2."""
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from unittest.mock import patch

from inchworm_core import Config
from merge_full import merge
from protocol import (PROMPT_SHA256, TASKS, atomic_json, bind_run, commit_image,
                      completed, load_prompts, paths, seed_for, sha, validate_outputs)
from run_window_full_geneval import aggregate_statistics, experiment_d_metrics, guard_statistics
from window_full_policies import EXPERIMENT_D, generate, summarize

HERE = Path(__file__).resolve().parent
NATIVE, G = 'llama256_native', 'llama256_G'
RETRY = 'llama256_retry_guard'
RETRY_CFG = Config(shift_quantile=.90)
RESOLUTION = 256
GRID = RESOLUTION // 16
TOKENS = GRID**2
CHECKPOINT = 't2i_XL_stage1_256.pt'
# https://huggingface.co/peizesun/llamagen_t2i/blob/main/t2i_XL_stage1_256.pt
EXPECTED_SHA = '87d94b9b11cd80f44bd69122a4d4ed28304956e0fba07edcafce08c7a2716600'
CFG = Config(shift_quantile=.91)
MARGIN = 0.12140592300530617
REV = 'ce98ec41803a74a90ce68c40ababa9eaeffeb4ec'
CODE = ('run_llama256_g.py', 'llamagen_backend.py', 'inchworm_core.py',
        'window_full_policies.py', 'protocol.py', 'merge_full.py',
        'run_window_full_geneval.py', 'efg.py', 'evaluate_benchmark.py', 'short_worker_tmp.py')


def read(p):
    return p.read_text(encoding='utf-8')


def info(p):
    return json.loads(read(p))


def checkpoint(a):
    return a.clean.parent/'llamagen_repro_20261117'/'models'/CHECKPOINT


def stamp(path):
    st = path.stat()
    return dict(size=st.st_size,mtime_ns=st.st_mtime_ns)


def verify_checkpoint(path):
    before = stamp(path)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    if before != stamp(path) or h.hexdigest() != EXPECTED_SHA:
        raise ValueError(f'Stage-1 checkpoint changed or failed SHA-256 verification: {path}')
    print('STAGE1_SHA256_OK',path,flush=True)
    return before


def check_inputs(a):
    setup = info(a.clean/'setup_complete.json')
    if (setup['status'], setup['source_revision'], setup['resolution'], setup['image_tokens'],
            setup['torch'], setup['transformers']) != ('installed', REV, 512, 1024, '2.4.1+cu121', '4.41.2'):
        raise ValueError('Unexpected installation in ' + str(a.clean))
    src = a.clean/'source'
    head = subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
    if head != REV or subprocess.call(['git','-C',str(src),'diff','--quiet','HEAD','--']):
        raise ValueError('Source revision changed')
    for _, _, files in info(a.clean/'asset_manifest.json'):
        for rel, size, _ in files:
            if rel == 't2i_XL_stage2_512.pt':
                continue
            if (a.clean/'models'/rel).stat().st_size != size:
                raise ValueError('Incomplete asset ' + rel)
    for file in (a.assets/'benchmarks/geneval/evaluation/evaluate_images.py',
                 a.assets/'benchmarks/mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py',
                 a.data/'models/GenEval/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth'):
        if not file.is_file():
            raise FileNotFoundError(file)
    if not any(f.is_file() and f.stat().st_size > 100_000_000
               for f in (a.data/'models/GenEval/clip_cache').rglob('*')):
        raise FileNotFoundError('Missing GenEval CLIP weights under ' + str(a.data))
    load_prompts(a.assets/'benchmarks/geneval/prompts/evaluation_metadata.jsonl')
    before = verify_checkpoint(checkpoint(a))
    if a.stamp_file:
        atomic_json(a.stamp_file,before)
    print('INPUTS_OK 553 prompts x 4 samples per method')


def settings(method):
    if method == RETRY:
        return 'retry_guard', RETRY_CFG, 0.0
    if method == G:
        return EXPERIMENT_D, CFG, MARGIN
    raise ValueError(method)


def policy_spec(method):
    if method == NATIVE:
        return None
    controller, cfg, gain = settings(method)
    spec = dict(controller=controller, config=asdict(cfg), min_gain=gain,
                branch_seed='seed + 2**63')
    if method == RETRY:
        for key in ('positions','alternatives','survivors','mean_weight'):
            del spec['config'][key]
        spec.update(retries_per_check=1, lookahead=False, ties='keep original',
                    selection='retry window mean strictly below original window mean')
    else:
        spec.update(calibration='fixed transfer from Janus-Pro-1B G, no LlamaGen tuning')
    return spec


def shared(a):
    setup = info(a.clean/'setup_complete.json')
    return dict(scope='full_shard', model='LlamaGen-XL-stage1', method=a.method,
                shards=a.shards, prompt_sha256=PROMPT_SHA256, resolution=RESOLUTION,
                samples_per_prompt=4, seed_rule='42 + 4*prompt_id + sample_id',
                image_tokens=TOKENS, cfg=7.5, temperature=1., top_k=1000, top_p=1.,
                dtype='bf16', tf32=True, checkpoint=CHECKPOINT,checkpoint_sha256=EXPECTED_SHA,
                grid=GRID, runtime={k:setup[k] for k in ('source_revision','torch','transformers')},
                base_install_manifest_sha256=sha(a.clean/'asset_manifest.json'),
                freeze_sha256=sha(a.clean/'environment.freeze.txt'),
                sources={f:sha(HERE/f) for f in CODE},
                policy=policy_spec(a.method))


def native_sample(model, cond, mask):
    # Observe upstream draws without sampling an extra token or changing logits.
    import torch
    import importlib
    upstream = importlib.import_module('autoregressive.models.generate')
    sample = upstream.sample
    hs = []
    def observe(*args, **kwargs):
        z, probs = sample(*args, **kwargs)
        p = probs.float()
        p = p / p.sum(-1, keepdim=True)
        hs.append(-(p*p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum())
        return z, probs
    with patch.object(upstream, 'sample', observe):
        codes = upstream.generate(model, cond, TOKENS, mask, cfg_scale=7.5,
                                  temperature=1., top_k=1000, top_p=1., sample_logits=True)
    return codes[0].tolist(), torch.stack(hs).tolist(), []


def policy_sample(model, cond, mask, seed, method=G):
    controller, cfg, gain = settings(method)
    import torch
    from llamagen_backend import LlamaGenBackend, State
    # Build RoPE on the same device as the upstream sampler. The backend installs
    # functional per-layer KV caches so an unsuccessful branch cannot alter a prefix.
    with torch.device(cond.device):
        model.setup_caches(2, cond.shape[1]+TOKENS, model.tok_embeddings.weight.dtype)
    backend = LlamaGenBackend(model, cond, mask, length=TOKENS)
    branch = torch.Generator(device=cond.device).manual_seed(seed + 2**63)
    try:
        return generate(backend, State(), TOKENS, controller, backend.sample,
                        lambda p: int(torch.multinomial(p.probabilities,1,generator=branch).item()),
                        cfg, min_gain=gain)
    finally:
        backend.close()


def retry_statistics(events):
    stats = summarize(events, TOKENS)
    ties = 0
    for event in events:
        candidate, = event['candidates']
        orig = event['original_mean_entropy']
        retry = event['retry_mean_entropy']
        if (candidate['position'] != event['slow'] + 1 or
                len(candidate['tokens']) != event['fast'] - event['slow'] or
                candidate['lookahead_entropy'] is not None or
                retry != mean(candidate['entropies']) or
                orig != mean(event['original_entropies']) or
                event['selected_mean_entropy'] != min(orig, retry) or
                event['selected'] != ('candidate' if retry < orig else 'original') or
                event['selected_tokens'] != (candidate['tokens'] if retry < orig else event['original_tokens'])):
            raise ValueError('Invalid whole-window retry or selection')
        ties += int(orig == retry)
    stats.update(ties_kept=ties, single_token_windows=sum(e['window_length']==1 for e in events))
    return stats


def retry_metrics(receipts):
    r = aggregate_statistics(receipts, image_tokens=TOKENS)
    checks, edits = r['total_checks'], r['changed_windows']
    if (edits != r['adopted_candidates'] or edits + r['kept_original'] != checks or
            any(x['statistics']['retry_windows'] != x['statistics']['checks'] for x in receipts)):
        raise ValueError('Inconsistent whole-window retry counts')
    return dict(r, mean_edits_per_image=edits/len(receipts),
                acceptance_rate_percent=100*r['adopted_candidates']/checks if checks else None,
                ties_kept=sum(x['statistics']['ties_kept'] for x in receipts),
                single_token_windows=sum(x['statistics']['single_token_windows'] for x in receipts))


def generate_shard(a):
    if not 0 <= a.index < a.shards <= 553:
        raise ValueError('Bad shard index')
    if Path(sys.prefix).resolve() != (a.clean/'env').resolve():
        raise RuntimeError('Generation must use the clean environment')
    if stamp(checkpoint(a)) != info(a.run/'verified_stage1.json'):
        raise RuntimeError('Stage-1 weights changed after submission')
    rows = load_prompts(a.assets/'benchmarks/geneval/prompts/evaluation_metadata.jsonl')
    ids = list(range(a.index,553,a.shards))
    out = a.run/'shards'/f'{a.method}_{a.index}'
    spec = dict(shared(a), shard_index=a.index, prompt_ids=ids)
    bind_run(out,spec)
    sys.path.insert(0,str(a.clean/'source'))
    import numpy as np
    import torch
    from PIL import Image
    from language.t5 import T5Embedder
    from autoregressive.models.gpt import GPT_models
    from tokenizer.tokenizer_image.vq_model import VQ_models
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires a BF16 CUDA device')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    models = a.clean/'models'
    with torch.inference_mode():
        vq = VQ_models['VQ-16'](codebook_size=16384,codebook_embed_dim=8).cuda().eval()
        vq.load_state_dict(torch.load(models/'vq_ds16_t2i.pt',map_location='cpu')['model'],strict=True)
        model = GPT_models['GPT-XL'](block_size=TOKENS,cls_token_num=120,model_type='t2i')
        model = model.cuda().bfloat16().eval()
        state = torch.load(checkpoint(a),map_location='cpu',weights_only=True)
        key = next(k for k in ('model','module','state_dict') if k in state)
        # The official code builds RoPE from the current grid at cache setup.
        if 'freqs_cis' not in model.state_dict():
            state[key].pop('freqs_cis',None)
        model.load_state_dict(state[key],strict=True)
        del state
        t5 = T5Embedder(device='cuda',local_cache=True,cache_dir=str(models/'t5-ckpt'),
                        dir_or_name='flan-t5-xl',torch_dtype=torch.bfloat16,model_max_length=120)
        for i in ids:
            cond = None
            for j in range(4):
                image_path, rec = paths(out,a.method,i,j)
                trace = rec.with_suffix('.json.gz')
                if completed(image_path,rec,spec,rows[i]):
                    if sha(trace) != info(rec)['trace_sha256']:
                        raise ValueError(f'Bad trace {trace}')
                    continue
                if cond is None:
                    features, mask = t5.get_text_embeddings([rows[i]['prompt']])
                    valid = int(mask[0].sum().item())
                    if not 1 <= valid <= 120 or not torch.isfinite(features).all().item():
                        raise ValueError(f'Invalid text features {i}')
                    mask = mask.flip([-1])
                    cond = torch.cat([features[:,valid:],features[:,:valid]],dim=1)*mask[:,:,None]
                seed = seed_for(i,j)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                np.random.seed(seed)
                if a.method == NATIVE:
                    zs, hs, events = native_sample(model,cond,mask)
                else:
                    zs, hs, events = policy_sample(model,cond,mask,seed,a.method)
                if len(zs)!=TOKENS or len(hs)!=TOKENS or not math.isfinite(mean(hs)):
                    raise ValueError('Invalid image token sequence')
                if a.method == RETRY:
                    stats = retry_statistics(events)
                else:
                    stats = summarize(events,TOKENS)
                    stats.update(guard_statistics(events,MARGIN))
                codes = torch.tensor([zs],device='cuda',dtype=torch.int)
                pixels = vq.decode_code(codes,[1,8,GRID,GRID])[0].float().cpu().numpy().transpose(1,2,0)
                if pixels.shape != (RESOLUTION,RESOLUTION,3) or not np.isfinite(pixels).all():
                    raise ValueError('Invalid decoded image')
                image = Image.fromarray(np.clip((pixels+1)*127.5+0.5,0,255).astype(np.uint8))
                trace.parent.mkdir(parents=True,exist_ok=True)
                tmp = trace.with_suffix('.part.gz')
                with gzip.open(tmp,'wt',encoding='utf-8',compresslevel=3) as f:
                    json.dump(dict(tokens=zs,entropies=hs,checks=events),f,allow_nan=False)
                tmp.replace(trace)
                commit_image(out,a.method,i,j,rows[i],spec,image,dict(
                    seed=seed,method=a.method,trace_sha256=sha(trace),statistics=stats,
                    final_image_mean_entropy=mean(hs),gpu=torch.cuda.get_device_name()))
                print('IMAGE_OK',a.method,i,j,'edits',stats['changed_windows'],flush=True)
    count = validate_outputs(out,a.method,rows,ids,4)
    atomic_json(out/'completed.json',dict(images=count,status='completed'))


def compare(folder):
    files = [folder/f'{m}.metrics.json' for m in (NATIVE,G)]
    if not all(p.is_file() for p in files):
        return
    b,g = map(info,files)
    for method,r in zip((NATIVE,G),(b,g)):
        if (r['method'],r['formal_complete_benchmark'],r['prompts'],r['images']) != (method,True,553,2212):
            raise ValueError('Invalid coverage')
    if b['common'] != g['common']:
        raise ValueError('Inconsistent paired settings')
    result = dict(native=b,G=g,delta_percentage_points=100*(g['overall']-b['overall']),
                  task_deltas_pp={t:100*(g['task_scores'][t]-b['task_scores'][t]) for t in TASKS})
    tmp = folder/f'comparison.{os.getpid()}.{os.environ.get("SLURM_JOB_ID","local")}.tmp'
    atomic_json(tmp,result)
    tmp.replace(folder/'comparison.json')
    print('G minus native (pp)',result['delta_percentage_points'])


def score(a):
    import evaluate_benchmark
    merge(a.assets,a.run,a.method,a.shards)
    out = a.run/'merged'
    s = info(out/f'{a.method}.coverage.json')['specification']
    if s != shared(a):
        raise ValueError('Different code, model or configuration')
    receipts = []
    for i in range(553):
        for j in range(4):
            _,p = paths(out,a.method,i,j)
            r = info(p)
            if r['seed']!=seed_for(i,j) or r['method']!=a.method or sha(p.with_suffix('.json.gz'))!=r['trace_sha256']:
                raise ValueError(f'Seed, method or trace mismatch {p}')
            receipts.append(r)
    metrics = (retry_metrics(receipts) if a.method == RETRY
               else experiment_d_metrics(receipts,image_tokens=TOKENS))
    folder = out/'evaluation'
    evaluate_benchmark.METHODS = [a.method]
    sys.argv = ['evaluate_benchmark.py','--root',str(a.assets),'--scratch',str(a.data),
                '--out',str(out),'--scope','full','--stage','evaluate']
    evaluate_benchmark.main()
    summary = info(folder/f'{a.method}.summary.json')
    common = {k:v for k,v in s.items() if k not in ('method','shards','policy')}
    common['evaluator_sha256'] = sha(a.assets/'benchmarks/geneval/evaluation/evaluate_images.py')
    metrics.update(summary,method=a.method,policy=s['policy'],common=common,
                   geneval_percent=100*summary['overall'])
    atomic_json(folder/f'{a.method}.metrics.json',metrics)
    print('GENEVAL_OK',a.method,metrics['geneval_percent'],flush=True)
    if a.method == RETRY:
        from llama256_comparison import write_report
        write_report(folder,metrics)
    else:
        compare(folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['inputs','generate','score'])
    for name in ('clean','assets','run','data'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--method',choices=[NATIVE,G,RETRY])
    parser.add_argument('--shards',type=int)
    parser.add_argument('--index',type=int)
    parser.add_argument('--stamp-file',type=Path)
    args = parser.parse_args()
    if args.action=='inputs':
        check_inputs(args)
    elif args.action=='generate':
        generate_shard(args)
    else:
        score(args)
