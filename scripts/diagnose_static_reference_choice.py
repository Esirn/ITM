#!/usr/bin/env python3
"""Bounded CPU probes of existing trained control branches; no MDM or sampling."""
from pathlib import Path
from collections import defaultdict
import json
import time

import numpy as np
import torch

from itm.models.mdm_correction import read, verify, artifact, encode_control
from itm.models.mdm_imu_control import MDMIMUControlConfig, make_imu_control_encoder
from run_expanded_canonical_training import ROOT, write


def main():
    out=ROOT/'outputs/itm_rework/analysis/static-reference-mechanism-20261014-v1'
    if out.exists():raise FileExistsError(out)
    plan_path=ROOT/'docs/itm_rework/protocol/publication_head_reference_ablation_20261014_v1/plan.json'
    plan=read(plan_path);analysis=Path(plan['analysis_directory'])
    live=read(analysis/'live.json')
    assert live['status']=='completed' and live['completion_analysis_status']=='passed'
    finals=[read(analysis/p['path']) for p in live['points'] if p['update']==8000]
    assert len(finals)==3
    out.mkdir(parents=True);start=time.monotonic();torch.set_num_threads(2)
    budget=dict(CPU_encoder_forwards=108,existing_checkpoints=6,sources=4,conditions=['observed','physical_static','missing'],
        maximum_seconds=300,threads=2,GPU_jobs=0,MDM_forwards=0,new_generations=0,training_updates=0)
    write(out/'plan.json',dict(training_plan=artifact(plan_path),checkpoints=[p['checkpoints'][a] for p in finals for a in ('absolute','delta')],
        inputs=[r['input'] for r in plan['previews']],budget=budget,code=artifact(Path(__file__)),
        interpretation='Physical-static probe uses saved zero-linear-acceleration and initial-orientation reference as an observation. Absolute branch receives no reference input.'))
    data={}
    for r in plan['previews']:
        with np.load(verify(r['input'])) as z:data[r['motion_id']]={k:z[k].copy() for k in ('imu','reference','timestamps','acceleration','orientation')}
    rows=[];count=[0]
    def counted(module,args):
        count[0]+=1
        if count[0]>budget['CPU_encoder_forwards'] or time.monotonic()-start>300:raise RuntimeError('CPU probe budget exceeded')
    for final in finals:
        for arm in ('absolute','delta'):
            state=torch.load(verify(final['checkpoints'][arm]),map_location='cpu',weights_only=True)
            config=MDMIMUControlConfig(**state['control_config']);mode=config.reference_mode
            assert mode==('none' if arm=='absolute' else 'static_delta')
            encoder=make_imu_control_encoder(config);encoder.load_state_dict(state['imu_encoder']);encoder.eval()
            for p in encoder.parameters():p.requires_grad_(False)
            encoder.register_forward_pre_hook(counted)
            weights=[state['adapters'][f'{i}.weight'] for i in range(8)]
            assert all(torch.count_nonzero(state['adapters'][f'{i}.bias']).item()==0 for i in range(8))
            for example in plan['previews']:
                mid=example['motion_id'];item=data[mid]
                for condition in budget['conditions']:
                    value=item['reference'] if condition=='physical_static' else item['imu']
                    y=dict(imu=torch.from_numpy(value[None]),sensor_mask=torch.tensor([[False,False,False,False,True,False]]),
                        imu_frame_mask=torch.ones(1,len(value),dtype=torch.bool),imu_timestamps=torch.from_numpy(item['timestamps'][None]),
                        imu_condition_present=torch.tensor([condition!='missing']))
                    if arm=='delta':y['imu_reference']=torch.from_numpy(item['reference'][None])
                    with torch.inference_mode():
                        control,present=encode_control(encoder,y,mode=mode)
                        residual=torch.stack([torch.nn.functional.linear(control,w,None) for w in weights])
                    per_layer=residual.double().square().mean((1,2,3)).sqrt().tolist()
                    row=dict(seed=final['seed'],arm=arm,motion_id=mid,condition=condition,condition_present=bool(present.item()),
                        reference_input_supplied='imu_reference' in y,encoded_control_RMS=float(control.double().square().mean().sqrt()),
                        projected_residual_RMS=float(residual.double().square().mean().sqrt()),
                        projected_residual_max_abs=float(residual.abs().max()),per_layer_projected_RMS=per_layer)
                    if condition=='missing' or (condition=='physical_static' and arm=='delta'):
                        assert row['projected_residual_max_abs']==0
                    if condition=='physical_static' and arm=='absolute':assert row['projected_residual_RMS']>0 and row['condition_present']
                    rows.append(row)
            del state,encoder,weights
    assert count[0]==108 and len(rows)==72
    lookup={(r['seed'],r['arm'],r['motion_id'],r['condition']):r for r in rows}
    for row in rows:
        observed=lookup[row['seed'],row['arm'],row['motion_id'],'observed']['projected_residual_RMS']
        row['residual_RMS_fraction_of_observed']=row['projected_residual_RMS']/observed if observed else None
    groups=defaultdict(list)
    for row in rows:groups[row['arm'],row['motion_id'],row['condition']].append(row)
    summary=[]
    for (arm,mid,condition),values in groups.items():
        summary.append(dict(arm=arm,motion_id=mid,condition=condition,training_seeds=3,
            mean_projected_residual_RMS=float(np.mean([r['projected_residual_RMS'] for r in values])),
            mean_fraction_of_observed=float(np.mean([r['residual_RMS_fraction_of_observed'] for r in values])),
            all_presence_flags=[r['condition_present'] for r in values]))
    # Reuse final saved metrics rather than generating new motions.
    paired_metrics=[]
    manifest=read(ROOT/'outputs/itm_rework/analysis/publication-data-20261014-v1/manifest.json')
    metric_keys=('observed_relative_position_mean_m','head_or_wrists_position_joint_proxy_m','observed_relative_velocity_RMSE_m_s','matching_score','root_path_RMSE_m')
    for example in plan['previews']:
        mid=example['motion_id'];source=next(r for r in manifest['cases'] if r['motion_id']==mid)
        row=dict(motion_id=mid,head_acceleration_RMS_m_s2=source['metrics']['head_acceleration_rms_m_s2'],
            head_orientation_excursion_deg=source['metrics']['head_orientation_excursion_deg'],
            normalized_head_input_reference_difference_RMS=float(np.sqrt(np.square(data[mid]['imu'][:,4].astype(float)-data[mid]['reference'][:,4]).mean())))
        for arm in ('absolute','delta'):
            method_rows=[next(r for r in p['methods'][arm]['rows'] if r['motion_id']==mid) for p in finals]
            row[arm]={k:float(np.mean([r['metrics'][k] for r in method_rows])) for k in metric_keys}
        paired_metrics.append(row)
    # Timing is an estimate from recorded file-completion intervals, not a new benchmark.
    timing=[];run=ROOT/'outputs/itm_rework/method/publication_head_reference_ablation_authorized_20261014_v1'
    for seed in (20261012,20261013,20261014):
        for arm in ('absolute','delta'):
            for update in range(800,8001,800):
                stamps=[(run/str(seed)/'artifacts'/arm/f'preview-{update:04d}'/(r['motion_id']+'.json')).stat().st_mtime for r in plan['previews']]
                timing.extend(np.diff(stamps).tolist())
    timing_summary=dict(intervals=len(timing),mean_seconds=float(np.mean(timing)),median_seconds=float(np.median(timing)),
        full_157val_3repeats_both_models_plus_MDM_samples=3297,estimated_sampling_hours=3297*float(np.mean(timing))/3600,
        note='Preview lengths differ from fullval; add initialization/evaluation and contention margin. Not a completion-time guarantee.')
    write(out/'rows.json',rows);write(out/'summary.json',summary);write(out/'paired_metrics.json',paired_metrics);write(out/'timing_estimate.json',timing_summary)
    result=dict(status='passed',CPU_encoder_forwards=count[0],MDM_forwards=0,GPU_jobs=0,new_generations=0,training_updates=0,
        records=72,delta_static_and_missing_residual_exact_zero=True,absolute_static_valid_residual_nonzero=True,
        absolute_observed_and_static_require_no_reference_input=True,elapsed_seconds=time.monotonic()-start,
        mechanism_supported='Exact reference match removes the additive control contribution; missing and static are conflated in its resulting residual, while presence flags remain distinct.',
        causal_matching_claim_supported=False,scope='Neural condition/residual probes; no new body-motion or sensor-closure validation.')
    write(out/'report.json',result)
    plot(out,summary,paired_metrics)
    write(out/'artifact_index.json',[artifact(p) for p in sorted(out.iterdir())])
    print(result,flush=True)


def plot(out,summary,paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids=[r['motion_id'] for r in paired];fig,axes=plt.subplots(1,2,figsize=(12,4.5));x=np.arange(len(ids))
    for offset,arm,color in ((-.18,'absolute','#146f90'),(.18,'delta','#a85526')):
        static=[next(r for r in summary if r['arm']==arm and r['motion_id']==mid and r['condition']=='physical_static')['mean_fraction_of_observed'] for mid in ids]
        axes[0].bar(x+offset,static,width=.36,label=arm,color=color)
        score=[r[arm]['matching_score'] for r in paired]
        axes[1].bar(x+offset,score,width=.36,label=arm,color=color)
    axes[0].set_title('Valid physical-static observation: projected control');axes[0].set_ylabel('Static / observed residual RMS (within each trained model)')
    axes[1].set_title('Existing final four-source Matching (three training seeds)');axes[1].set_ylabel('Matching distance (lower)')
    for ax in axes:ax.set_xticks(x,ids);ax.legend();ax.grid(axis='y',alpha=.2)
    fig.text(.04,.012,'CPU control probes only; residual magnitude is not a physical control metric. Observed low acceleration does not imply reference equality.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1))
    for suffix in ('png','pdf'):fig.savefig(out/('control_probe.'+suffix),dpi=160)
    plt.close(fig)


if __name__=='__main__':main()
