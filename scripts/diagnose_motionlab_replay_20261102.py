#!/usr/bin/env python3
"""Bounded diagnostic of historical val replay only; no test performance outputs."""
from pathlib import Path
import json,time,os
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha
from run_expanded_canonical_training import write
from run_publication_motionlab_v3 import sample,addressed_seed
from publication_motionlab_runtime_v2 import load_backbone,parameter_digest
from publication_motionlab_text_cache import load_text_cache

OUT=ROOT/'outputs/itm_rework/protocol/motionlab_replay_diagnostic_20261102_v1'
OUT.mkdir(parents=True,exist_ok=False)
started=time.monotonic();torch.set_num_threads(2);torch.cuda.set_device(0)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
plan=read(ROOT/'docs/itm_rework/protocol/publication_motionlab_formal_20261017_v3/plan.json')
model,dm=load_backbone(plan)
dataset=read(verify(plan['dataset']));ids=sorted(r['motion_id'] for r in dataset['records'])
cache,empty=load_text_cache(verify(plan['text_cache']),ids)
mid='001539';ref=ROOT/'outputs/itm_rework/method/publication_motionlab_formal_authorized_20261017_v3/20261012/artifacts/final/8000/motionlab_text-20261112'/f'{mid}.npz'
with np.load(ref) as z:expected=z['native_motionlab263'].copy()
seed=addressed_seed(plan['checkpoint']['sha256'],20261112,mid)
description=dict(status='diagnosing',source='historical val001539 only',seed=seed,frames=len(expected),
    base_digest=parameter_digest(model),expected_digest=read(ref.parents[3]/'interface.json')['base_parameter_sha256'],
    matmul_precision=torch.get_float32_matmul_precision(),allow_tf32=torch.backends.cuda.matmul.allow_tf32,
    torch_version=torch.__version__,instructions={k:array_sha(model.instructions[k]) for k in ['uncond','text','hint','text_hint']},
    old_text_hash=[array_sha(v) for v in cache[mid]],empty_hash=[array_sha(v) for v in empty],model_calls=0)
write(OUT/'status.json',description)
text=tuple(torch.from_numpy(v).cuda() for v in cache[mid]);blank=tuple(torch.from_numpy(v).cuda() for v in empty)
rows=[]
with torch.no_grad():
    for label in ['original_flags','highest_flags']:
        if label=='highest_flags':torch.set_float32_matmul_precision('highest')
        actual,calls=sample(model,text,blank,len(expected),seed)
        a=actual[0].cpu().numpy();np.savez_compressed(OUT/(label+'.npz'),features=a)
        rows.append(dict(label=label,calls=calls,max_error=float(np.abs(a-expected).max()),
                         precision=torch.get_float32_matmul_precision(),allow_tf32=torch.backends.cuda.matmul.allow_tf32))
description.update(status='diagnostic_completed',rows=rows,model_calls=400,elapsed_seconds=time.monotonic()-started)
write(OUT/'status.json',description);print(json.dumps(description),flush=True)
