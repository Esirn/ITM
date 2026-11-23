"""Bounded historical-only mechanism check: fresh vs prewarmed XPos cache."""
from pathlib import Path
import time,json,os
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,array_sha
from run_expanded_canonical_training import write
from publication_motionlab_runtime_v2 import load_backbone,parameter_digest
from publication_motionlab_text_cache import load_text_cache
from itm.models.publication_motionlab import sample,addressed_seed

OUT=ROOT/'outputs/itm_rework/protocol/motionlab_cache_diagnostic_20261102_v1'
OUT.mkdir(parents=True,exist_ok=False)
started=time.monotonic();torch.set_num_threads(2);torch.cuda.set_device(0)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
plan=read(ROOT/'docs/itm_rework/protocol/publication_motionlab_formal_20261017_v3/plan.json')
model,dm=load_backbone(plan)
dataset=read(verify(plan['dataset']));ids=sorted(r['motion_id'] for r in dataset['records'])
cache,empty=load_text_cache(verify(plan['text_cache']),ids)
ropes=[(n,m) for n,m in model.denoiser.named_modules() if type(m).__name__=='RotaryEmbedding']
def state():
    return [dict(name=n,cached_freqs_seq_len=int(m.cached_freqs_seq_len),cached_scales_seq_len=int(m.cached_scales_seq_len)) for n,m in ropes]
mid='001539';ref=ROOT/'outputs/itm_rework/method/publication_motionlab_formal_authorized_20261017_v3/20261012/artifacts/final/8000/motionlab_text-20261112'/f'{mid}.npz'
with np.load(ref) as z:expected=z['native_motionlab263'].copy()
report=dict(status='running',before=state(),source='historical val001539 only',hypothesis='XPos cached scale center depends on prior maximum length',rows=[])
write(OUT/'status.json',report)
seed=addressed_seed(plan['checkpoint']['sha256'],20261112,mid)
text=tuple(torch.from_numpy(v).cuda() for v in cache[mid]);blank=tuple(torch.from_numpy(v).cuda() for v in empty)
with torch.no_grad():
    for label in ['fresh','prewarm196']:
        if label=='prewarm196':
            for _,m in ropes:
                seq=m.get_seq_pos(196,device='cuda:0',dtype=torch.float32)
                m.forward(seq,seq_len=196);m.get_scale(seq,seq_len=196)
        actual,calls=sample(model,text,blank,len(expected),seed)
        a=actual[0].cpu().numpy();np.savez_compressed(OUT/(label+'.npz'),features=a)
        report['rows'].append(dict(label=label,calls=calls,max_error=float(np.abs(a-expected).max()),cache=state()))
        write(OUT/'status.json',report)
        assert time.monotonic()-started<300
report.update(status='completed',elapsed_seconds=time.monotonic()-started)
write(OUT/'status.json',report);print(json.dumps(report),flush=True)
