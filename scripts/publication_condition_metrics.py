"""Source-matched negative controls and population statistics; no resampling."""
import hashlib
import numpy as np
from publication_head_full_metrics import metric_mean,retrieval_scores,fid_low_rank,seed_aggregate


def donor_map(examples,seed=20261015):
    groups={}
    for row in examples:groups.setdefault(row['frames'],[]).append(row)
    mapping={};excluded=[]
    for frames,group in sorted(groups.items()):
        if len(group)<2:excluded.extend(r['motion_id'] for r in group);continue
        ordered=sorted(group,key=lambda r:hashlib.sha256(f'{seed}:{r["motion_id"]}'.encode()).hexdigest())
        for i,row in enumerate(ordered):
            donor=ordered[(i+1)%len(ordered)]
            if row['source_group_id']==donor['source_group_id']:raise ValueError('Independent donor source required')
            mapping[row['motion_id']]=donor['motion_id']
    return dict(sorted(mapping.items())),sorted(excluded)


def alter_inputs(item,condition,donor=None):
    result=dict(item)
    if condition=='text_off':return result,dict(text_present=False,imu_present=True)
    if condition!='imu_mismatch' or donor is None:raise ValueError('Explicit negative-control condition required')
    if item['imu'].shape!=donor['imu'].shape or not np.array_equal(item['timestamps'],donor['timestamps']):raise ValueError('Exact length and real time required; no stretching or crop')
    result['imu']=item['imu'].copy();result['imu'][:,4]=donor['imu'][:,4]
    return result,dict(text_present=True,imu_present=True)


def population(rows,text,generated,gt,groups,diversity_seed):
    matching,ranks=retrieval_scores(text,generated,groups)
    copied=[]
    for i,row in enumerate(rows):
        metrics={k:v for k,v in row['metrics'].items() if not k.startswith('R_precision_') and k!='retrieval_rank_32candidate'}
        metrics.update(matching_score=float(matching[i]),retrieval_rank_32candidate=int(ranks[i]))
        for k in (1,2,3):metrics[f'R_precision_top{k}_32candidate']=float(ranks[i]<=k)
        copied.append(dict(row,metrics=metrics))
    metrics=metric_mean([r['metrics'] for r in copied]);n=len(rows)
    metrics['FID_fullbody']=dict(mean=fid_low_rank(gt,generated),valid_sources=n,total_sources=n)
    rng=np.random.RandomState(diversity_seed);count=min(150,n-1);a,b=[rng.choice(n,count,replace=False) for _ in range(2)]
    value=float(np.linalg.norm(generated[a].astype(float)-generated[b].astype(float),axis=-1).mean())
    metrics['Diversity_fixedpairs']=dict(mean=value,valid_sources=n,total_sources=n,pairs=count)
    return copied,metrics


def aggregate_conditions(passes):
    result={}
    for condition in ('paired','imu_off','text_off','imu_mismatch'):
        selected=[dict(p,arm='MDM' if condition=='imu_off' else 'absolute',metrics=p['common_metrics']) for p in passes if p['condition']==condition]
        if selected:result[condition]=seed_aggregate(selected)['MDM' if condition=='imu_off' else 'absolute']
    return result
