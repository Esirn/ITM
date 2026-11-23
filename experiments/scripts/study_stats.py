"""Descriptive study analysis using actual exported browser events."""
import argparse,csv,itertools,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

def summarize(paths):
    trials=defaultdict(list)
    for p in paths:
        for line in p.read_text().splitlines():
            if line.strip():
                e=json.loads(line);trials[e['trial']].append(e)
    rows=[]
    for tid,events in trials.items():
        first=events[0];last=events[-1]
        if first['event']!='start' or any(e['ms']<a['ms'] for a,e in zip(events,events[1:])) or any((e['participant'],e['task'],e['condition'])!=(first['participant'],first['task'],first['condition']) for e in events):raise ValueError('Invalid trial '+tid)
        if sum(e['event']=='start' for e in events)!=1 or any(e['event']=='finish' for e in events[:-1]):raise ValueError('Duplicate or concatenated trial')
        done=last['event']=='finish'
        if done and not any(e['event']=='generated' and e['run']==last['run'] and last['seed'] in e['seeds'] for e in events):raise ValueError('Selection has no candidate')
        rows.append(dict(trial=tid,participant=first['participant'],task=first['task'],condition=first['condition'],completed=done,seconds=(last['ms']-first['ms'])/1000 if done else None,iterations=sum(e['event']=='generate' for e in events),errors=sum(e['event']=='error' for e in events)))
    return rows

def contrasts(rows,metric):
    data=defaultdict(dict)
    for r in rows:
        if r['completed']:data[(r['participant'],r['task'])].setdefault(r['condition'],[]).append(r[metric])
    effects=[]
    for ref in ['text','imu']:
        by=defaultdict(list)
        for (pid,task),v in data.items():
            if set(v)=={'text','imu','both'}:by[pid].append(np.mean(v['both'])-np.mean(v[ref]))
        d=np.array([np.mean(v) for v in by.values()]);n=len(d)
        if n<2:
            effects.append(dict(reference=ref,n=n));continue
        boot=np.random.default_rng(20261120).choice(d,(5000,n)).mean(1)
        effects.append(dict(reference=ref,n=n,paired_mean=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),p=float(wilcoxon(d).pvalue) if np.any(d) else 1.))
    order=sorted([i for i,e in enumerate(effects) if 'p' in e],key=lambda i:effects[i]['p'])
    lower=0
    for rank,i in enumerate(order):
        lower=max(lower,min(1,(2-rank)*effects[i]['p']));effects[i]['holm_p']=lower
    return effects

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('logs',nargs='+',type=Path);args=p.parse_args()
    rows=summarize(args.logs)
    print(json.dumps(dict(trials=rows,completed_time_contrasts=contrasts(rows,'seconds'),iteration_contrasts=contrasts(rows,'iterations')),indent=2))
