"""Publish live progress, two-noise examples, and a completion receipt for the forearm queue."""
import time
from datetime import datetime,timedelta

import numpy as np
import torch

from run_forearm_half_grid_20261201 import OUT, artifact, compact, directory, prior, read, verify


def mm_reviews(plan,mean,std):
    parts = plan['parts']
    first = parts[0]
    extra = next(p for p in parts if p['stage']=='mm' and p['job']['training_seed']==20261012 and p['draw']==20261115)
    for mid in plan['review_ids']:
        path = OUT/'mm'/'review'/(mid+'.json')
        if path.exists() or not (directory(extra)/'records'/(mid+'.json')).exists():
            continue
        clips,metrics = {},{}
        orig = read(OUT/'test'/'review'/(mid+'.json'))
        for part,ending in [(first,'a'),(extra,'b')]:
            record = read(directory(part)/'records'/(mid+'.json'))
            for key,ref,array in [('full','archive','paired'),('half','features','half')]:
                with np.load(verify(record[ref])) as z:
                    normalized = z[array]
                motion = prior.recover_from_ric_torch(torch.from_numpy(normalized*std+mean)).numpy()
                clips[key+ending] = motion.round(4).tolist()
                metrics[key+ending] = record['metrics'][key]
        compact(path,dict(mid=mid,caption=orig['caption'],gt=orig['gt'],motions=clips,metrics=metrics))


def watch():
    plan = read(OUT/'plan.json')
    deadline = datetime.fromisoformat(plan['deadline'])
    _,_,_,mean,std,_,_ = prior.assets()
    while True:
        now = prior.now()
        cards = []
        for gpu in (0,1):
            f = OUT/str(gpu)/'progress.json'
            cards.append(read(f) if f.exists() else dict(status='loading',done=0,total=3072))
        mm_reviews(plan,mean,std)
        summaries = {}
        for view in ('test','mm','edit/straight','edit/squat','edit/conflict'):
            options = ('summary','latest','first32') if view=='test' else ('summary',)
            for name in options:
                path = OUT/view/(name+'.json')
                if path.exists():
                    summaries[view] = str(path.relative_to(OUT))
                    break
        complete = all(c['status']=='completed' for c in cards)
        if complete:
            expected = [OUT/'test'/'summary.json',OUT/'mm'/'summary.json',OUT/'edit'/'summary.json']
            assert all(p.is_file() for p in expected) and len(read(expected[0])['cells'])==9
            assert sum(len(list(directory(p).joinpath('records').glob('*.json'))) for p in plan['parts'])==6144
            compact(OUT/'completion.json',dict(new_samples=6144,completed=now.isoformat(),
                    cells=len(plan['parts']),reports=[artifact(f) for f in expected]))
        compact(OUT/'dashboard.json',dict(cards=cards,complete=complete,summaries=summaries,updated=now.isoformat()))
        if complete or all(c['status'] in ('completed','stopped') for c in cards) or now>deadline+timedelta(minutes=5):
            return
        time.sleep(12)


if __name__=='__main__':
    torch.set_num_threads(1)
    watch()
