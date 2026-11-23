#!/usr/bin/env python3
"""Full157 evaluation of two newly trained sensor configurations."""
import argparse,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha,encode_control
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from itm.metrics.humanml_semantics import evaluator_features,padded_motion,restore_embedding_order
from run_mdm_correction_worker import batch_inputs
from run_expanded_canonical_training import write
from run_publication_injection_full_v2 import FullGuard,co_embeddings
from publication_injection_full_metrics_v2 import retrieval_scores,fid_low_rank,metric_mean,seed_aggregate
from publication_sensor_metrics import SLOTS,with_sensor_config,sensor_metrics,load_sensor_model
from analyze_head_condition_contribution import quality_proxy
from evaluate_head_semantics import load_evaluator
SEEDS=[20261012,20261013,20261014]
SAMPLES=[20261112,20261113,20261114]
MODES={'wrists':'none','head_wrists':'none'}

def worker(plan_path,context_path,output):
    plan,context=read(plan_path),read(context_path);guard=FullGuard(context,plan)
    try:
        if artifact(plan_path)!=context['plan'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=context['gpu_uuid']:
            raise ValueError('Frozen plan / physical GPU identity mismatch')
        for a in plan['expected_artifacts']:verify(a)
        job=context['job'];arm=job['arm'];mode=MODES[arm]
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.manual_seed(job['training_seed'] or SEEDS[0]);np.random.seed(job['sampling_seed'])
        dataset=read(verify(plan['dataset']));examples=plan['examples'];data={}
        for r in examples:
            with np.load(verify(r['input']),allow_pickle=False) as z:
                data[r['motion_id']]={k:z[k].copy() for k in ('motion','gt','imu','reference','timestamps')}
            data[r['motion_id']]=with_sensor_config(dict(data[r['motion_id']],text=r['caption']),arm)
        mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
        state=torch.load(verify(job['checkpoint']),map_location='cpu',weights_only=True)
        if state['updates']!=8000 or state['control_config']['reference_mode']!=mode or not state['adapter_bias_frozen_zero']:
            raise ValueError('Final budget checkpoint identity required')
        model,diffusion,controlled,encoder,original,handles,backbone=load_sensor_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0',arm)
        assert state['checkpoint_schema']=='publication-sensor-config-v1' and state['sensor_config']==arm and state['sensor_slots']==SLOTS[arm]
        model.eval()
        for p in model.parameters():p.requires_grad_(False)
        for a in controlled.adapters:
            if a.bias is None or torch.count_nonzero(a.bias).item():raise ValueError('Zero adapter bias required')
        del state
        model.register_forward_pre_hook(guard.forward);encoder.register_forward_pre_hook(guard.encoder_forward)
        output.mkdir(parents=True,exist_ok=False)
        public=Path(plan['analysis_directory'])/'cases'/job['id'];public.mkdir(parents=True,exist_ok=False)
        guard.state['phase']='caption_cache';guard.publish();cache={}
        ordered=sorted(dataset['records'],key=lambda r:r['motion_id'])
        with torch.inference_mode():
            for start in range(0,len(ordered),64):
                rows=ordered[start:start+64];embed=model.encode_text([r['text'] for r in rows]).detach()
                guard.ensure_finite(embed,'CLIP cache');guard.state['caption_batches']+=1;guard.state['caption_examples']+=len(rows)
                for i,r in enumerate(rows):
                    if r['motion_id'] in data:cache[r['motion_id']]=embed[:,i:i+1].clone()
        guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
        features=[];rows=[];guard.state['phase']='sampling';guard.publish()
        for r in examples:
            sample_started=time.monotonic()
            mid=r['motion_id'];item=data[mid]
            # This assembly consumes length and conditioning only; no GT features reach MDM.
            condition=dict(item,motion=np.zeros((r['frames'],263),dtype=np.float32))
            _,y=batch_inputs([condition],[dict(text_present=True,imu_present=arm!='MDM')],'cuda:0');y['text_embed']=cache[mid]
            if arm=='MDM':y['imu_control']=torch.zeros((1,r['frames'],512),device='cuda:0')
            else:
                with torch.inference_mode():y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode=mode)
            y['imu_control_mode']=mode;y.pop('imu_reference')
            y.update(text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
            generated,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                sample_seed=job['sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],run_guard=guard)
            joints=backbone.decode_motion(generated);guard.ensure_finite(joints,'Decoded motion')
            motion=joints[0].cpu().numpy();f=generated[0,:,0].T.cpu().numpy();features.append(f)
            contact=np.rint((item['motion']*std+mean)[:,-4:]).astype(bool)
            assert np.allclose((item['motion']*std+mean)[:,-4:],contact,atol=2e-5)
            metrics=sensor_metrics(motion,item['gt'])
            metrics={k:v for k,v in metrics.items() if isinstance(v,(float,int)) and not isinstance(v,bool)}
            metrics.update(quality_proxy(motion,contact))
            path=output/(mid+'.npz')
            np.savez_compressed(path,normalized_humanml263=generated.cpu().numpy(),motion=motion[None],frame_mask=np.ones((1,r['frames']),bool))
            metadata=dict(arm=arm,training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],motion_id=mid,
                checkpoint=job['checkpoint'],input=r['input'],random_plans=random,text_embedding_sha256=array_sha(cache[mid]),
                source=artifact(path),metrics=metrics,sampling_elapsed_seconds=time.monotonic()-sample_started)
            write(path.with_suffix('.json'),metadata)
            write(public/(mid+'.json'),dict(arm=arm,motion_id=mid,motion=motion.tolist(),metrics=metrics,provenance=metadata))
            rows.append(metadata);guard.state['samples']+=1;guard.state['decodes']+=1
            guard.state['active_case']=mid;guard.publish()
            print(job['id'],mid,guard.state['samples'],'/157',flush=True)
        guard.state['phase']='semantic_evaluation';guard.publish()
        evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
        means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
        gt_text,gt_motion=co_embeddings(evaluator,vectorizer,examples,[data[r['motion_id']]['motion'] for r in examples],means,guard)
        text,embedding=co_embeddings(evaluator,vectorizer,examples,features,means,guard)
        np.testing.assert_allclose(text,gt_text,atol=2e-5,rtol=2e-5)
        matching,ranks=retrieval_scores(text,embedding,plan['retrieval']['groups'])
        for i,row in enumerate(rows):
            row['metrics'].update(matching_score=float(matching[i]),R_precision_top1_32candidate=float(ranks[i]<=1),
                R_precision_top2_32candidate=float(ranks[i]<=2),R_precision_top3_32candidate=float(ranks[i]<=3),retrieval_rank_32candidate=int(ranks[i]))
            write(output/(row['motion_id']+'.json'),row)
            page=read(public/(row['motion_id']+'.json'));page['metrics']=row['metrics'];page['provenance']=row;write(public/(row['motion_id']+'.json'),page)
        metrics=metric_mean([r['metrics'] for r in rows])
        fid=fid_low_rank(gt_motion,embedding)
        div=plan['diversity'];diversity=float(np.linalg.norm(embedding[div['first']].astype(np.float64)-embedding[div['second']].astype(np.float64),axis=-1).mean())
        metrics['FID_fullbody']=dict(mean=fid,valid_sources=157,total_sources=157)
        metrics['Diversity_150pairs']=dict(mean=diversity,valid_sources=157,total_sources=157,pairs=150)
        np.savez_compressed(output/'embeddings.npz',text=text,generated=embedding,GT=gt_motion,ids=np.array([r['motion_id'] for r in examples]))
        parity=[]
        if job['sampling_seed']==SAMPLES[0]:
            base=Path(plan['training_run'])/str(job['training_seed'] or SEEDS[0])/'artifacts'/arm/'preview-8000'
            for mid in ('001539','002137','014437','012696'):
                old=base/(mid+'.npz')
                # Historical baseline was written at update0, not selected from previews.
                if arm=='MDM' and not old.exists():
                    matches=list((base.parent).glob('preview-*'+'/'+mid+'.npz'))
                    if len(matches)!=1:raise ValueError('Unique historical MDM reference required')
                    old=matches[0]
                with np.load(old) as a,np.load(output/(mid+'.npz')) as b:
                    error=float(np.max(np.abs(a['normalized_humanml263'].astype(np.float64)-b['normalized_humanml263'].astype(np.float64))))
                parity.append(dict(motion_id=mid,reference=artifact(old),max_feature_error=error))
                if error>2e-5:raise ValueError('Historical fixed-noise sampling parity failed')
        assert guard.state['samples']==guard.state['decodes']==157 and guard.state['mdm_calls']==157000
        assert guard.state['encoder_calls']==157
        assert guard.state['caption_batches']==23 and guard.state['caption_examples']==1437 and guard.state['semantic_batches']==10
        result=dict(**job,metrics=metrics,rows=rows,embeddings=artifact(output/'embeddings.npz'),case_directory=str(public.relative_to(Path(plan['analysis_directory']))),
            parity=parity,subgroups={})
        for name,key,threshold in [('low_acceleration','acceleration_RMS_m_s2',plan['subgroups']['low_acceleration_threshold_m_s2']),
                ('low_orientation','orientation_RMS_from_initial_deg',plan['subgroups']['low_orientation_threshold_deg'])]:
            selected=[row['metrics'] for row,r in zip(rows,examples) if r[key]<=threshold]
            result['subgroups'][name]=dict(sources=len(selected),metrics=metric_mean(selected))
        write(output/'pass.json',result);write(Path(plan['analysis_directory'])/'passes'/(job['id']+'.json'),result)
        guard.state.update(status='completed',phase='completed');guard.publish()
    except BaseException as error:
        guard.state.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));guard.publish();raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--context',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    worker(a.plan.resolve(),a.context.resolve(),a.output.resolve())
