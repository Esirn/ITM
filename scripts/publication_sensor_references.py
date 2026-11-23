"""Read-only head/MDM references, with identical head and wrist metric columns."""
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write
from publication_sensor_metrics import sensor_metrics
from analyze_head_condition_contribution import quality_proxy

OLD_RUN=ROOT/'outputs/itm_rework/method/publication_head_reference_ablation_authorized_20261014_v1'
OLD_FULL=ROOT/'docs/itm_rework/protocol/publication_head_full_20261014_v1/plan.json'


def augmented_metrics(row,gt,contacts):
    with np.load(verify(row['source'])) as z:motion=z['motion'][0].copy()
    metrics=sensor_metrics(motion,gt);metrics.update(quality_proxy(motion,contacts))
    metrics.update({k:v for k,v in row['metrics'].items() if k in ['matching_score','R_precision_top1_32candidate',
        'R_precision_top2_32candidate','R_precision_top3_32candidate','retrieval_rank_32candidate']})
    return motion,metrics


def reference_point(plan,seed,update):
    old_update=update if plan['stage']=='formal' else 0
    point=read(OLD_RUN/str(seed)/'artifacts'/f'point-{old_update:04d}.json');methods={}
    dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    for oldarm,method in point['methods'].items():
        if oldarm not in ('absolute','MDM'):continue
        arm='head' if oldarm=='absolute' else 'MDM';rows=[];directory=Path('references')/str(seed)/arm/f'{old_update:04d}'
        for row,r in zip(method['rows'],plan['previews']):
            assert row['motion_id']==r['motion_id']
            with np.load(verify(r['input'])) as z:
                gt=z['gt'].copy();contacts=np.rint((z['motion']*std+mean)[:,-4:]).astype(bool);head=z['acceleration'][:,4].tolist();wrists=z['acceleration'][:,:2].tolist();timestamps=z['timestamps'].tolist()
            motion,metrics=augmented_metrics(row,gt,contacts)
            rows.append(dict(row,metrics=metrics))
            destination=Path(plan['analysis_directory'])/directory/(row['motion_id']+'.json')
            if not destination.exists():write(destination,dict(**r,arm=arm,motion=motion.tolist(),gt=gt.tolist(),metrics=metrics,
                timestamps=timestamps,head_acceleration=head,wrists_acceleration=wrists,provenance=dict(historical_arm=oldarm,source=row['source'],recomputed_metric_bundle=True)))
        means={k:float(np.mean([r['metrics'][k] for r in rows if r['metrics'][k] is not None])) if any(r['metrics'][k] is not None for r in rows) else None for k in rows[0]['metrics']}
        methods[arm]=dict(method,rows=rows,means=means,case_directory=str(directory),reused=True,historical_arm=oldarm)
    return point,methods
