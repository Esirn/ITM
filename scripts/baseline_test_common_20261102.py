"""Shared statistics for fixed-source baseline tests; no model selection or sampling."""
from collections import defaultdict
import numpy as np
from publication_multimodality_metrics import bootstrap_means


def summarize(rows):
    result=[]
    for arm in dict.fromkeys(r['arm'] for r in rows):
        selected=[r for r in rows if r['arm']==arm]
        seeds=list(dict.fromkeys(r['training_seed'] for r in selected))
        metrics={}
        for key in sorted({k for r in selected for k in r['metrics']}):
            values=[];sources=set();count=0
            for seed in seeds:
                group=[r for r in selected if r['training_seed']==seed and
                       isinstance(r['metrics'].get(key),(int,float))]
                if group:
                    values.append(float(np.mean([r['metrics'][key] for r in group])))
                    sources.update(r['motion_id'] for r in group);count+=len(group)
            metrics[key]=dict(mean=float(np.mean(values)) if values else None,
                training_seed_std=float(np.std(values,ddof=1)) if len(values)>1 else None,
                valid_sources=len(sources),valid_outputs=count)
        result.append(dict(arm=arm,sources=len({r['motion_id'] for r in selected}),outputs=len(selected),metrics=metrics))
    return result


def source_effects(rows,contrasts,keys):
    by_source=defaultdict(lambda:defaultdict(list))
    for r in rows:by_source[r['motion_id']][r['arm']].append(r['metrics'])
    result={}
    for one,two in contrasts:
        effects={}
        for key in keys:
            values=[]
            for mid,arms in sorted(by_source.items()):
                if one not in arms or two not in arms:continue
                a,b=([r.get(key) for r in arms[arm]] for arm in [one,two])
                if any(not isinstance(v,(int,float)) for v in a+b):continue
                values.append(float(np.mean(a)-np.mean(b)))
            if values:effects[key]=dict(mean_difference=float(np.mean(values)),
                source_bootstrap95CI=bootstrap_means(values,seed=20261021),sources=len(values))
        result[one+'-minus-'+two]=effects
    return result


def unique_artifacts(values):
    refs={}
    for a in values:
        if a['path'] in refs:assert refs[a['path']]==a
        refs[a['path']]=a
    return list(refs.values())
