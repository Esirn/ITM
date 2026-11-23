"""Small paired development experiment, using the frozen November 6 model and noise."""
import argparse
import fcntl
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from itm.data.transpose_placement import configured
from itm.models.mdm_correction import ROOT, artifact, encode_control, read, verify
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_controlnet_baseline import convert_loaded_model
from itm.models.inertial_sampling_feedback_20261105 import InertialPredictionFeedback, sample_feedback_ddpm
from itm.models.observable_text_feedback_20261106 import ObservableTextFeedback
from itm.models.paired_challenge_feedback import SmoothObservationFeedback, AnchoredTextFeedback
from itm.data.humanml_torch import recover_from_ric_torch
from observable_text_night_common_20261106 import load_data, edited_metrics
from evaluate_head_semantics import load_evaluator
from mdm_ric_only_runtime import load_ric_model
from run_mdm_correction_worker import batch_inputs
from run_publication_injection_full_v2 import co_embeddings
from run_publication_test_main import compact

BASE = ROOT/'docs/itm_rework/protocol/observable_text_night_20261106_v1/plan.json'
HISTORY = ROOT/'outputs/itm_rework/analysis/observable-text-night-20261106-v1'
ARMS = {'native': ['strong','m1','weaker_m1','smooth'],
        'wave': ['strong','m1','m2','weak_text','anchor','protected'],
        'conflict': ['strong','m1','m2','weak_text','anchor','protected']}
SENTENCE = {'wave': 'a person waves with right hand.',
            'conflict': 'a person waves with right hand while keeping their head completely still.'}
WORDS = 'a/DET person/NOUN wave/VERB with/ADP right/ADJ hand/NOUN'
CLAUSE = ' while/SCONJ keep/VERB their/DET head/NOUN completely/ADV still/ADJ'


def tasks(plan):
    result = []
    for group in ARMS:
        ids = plan['main_ids'][:8] if group == 'native' else [e['motion_id'] for e in plan['conflict_selection']['selected'][:4]]
        for mid in ids:
            row = dict(plan['native_by_id'][mid],group=group,task_id=mid+'_'+group)
            if group != 'native':
                tokens = ['sos/OTHER']+(WORDS+(CLAUSE if group=='conflict' else '')).split()+['eos/OTHER']
                row.update(caption=SENTENCE[group],caption_length=len(tokens),tokens=tokens+['unk/OTHER']*(22-len(tokens)))
            result.append(row)
    return result


def controller(arm, kwargs):
    if arm in ('strong','weak_text'):
        return None
    if arm in ('m1','weaker_m1'):
        return InertialPredictionFeedback(mode='translation',**dict(kwargs,strength=.20 if arm=='weaker_m1' else .25))
    if arm=='smooth':
        return SmoothObservationFeedback(**kwargs)
    if arm=='m2':
        return ObservableTextFeedback(mode='m2',**kwargs)
    return AnchoredTextFeedback(protect_increment=arm=='protected',**kwargs)


class Guard:
    def __init__(self):
        self.end = time.monotonic()+1800
        self.state = {'semantic_batches':0}
        self.calls = 0

    def check(self):
        if time.monotonic()>self.end or torch.cuda.max_memory_allocated()>8*1024**3:
            raise RuntimeError('Development probe resource budget reached')

    def before_denoise(self,*_):
        self.check()
        self.calls += 1
        if self.calls>65000:
            raise RuntimeError('Prediction budget reached')


def run(out):
    old = read(BASE)
    assert os.environ['CUDA_VISIBLE_DEVICES']==old['preferred_gpu_uuid']
    cases = tasks(old)
    out.mkdir(exist_ok=False,parents=True)
    plan = dict(tasks=cases, arms=ARMS,training_seed=20261012,sampling_seed=20261112,
                strength=.25,weak_strength=.20,weak_text_scale=1.,smooth_seconds=.025,
                source_plan=artifact(BASE),model=old['model_by_seed']['20261012'],settings=old['settings'],
                source_files=[artifact(Path(__file__)),artifact(ROOT/'src/itm/models/paired_challenge_feedback.py')],
                hypothesis='Lower jerk near matched acceleration error; preserve right-hand action under conflicting head clause.',
                scope='Fixed first 8 main validation IDs and first 4 preselected dynamic-head validation IDs. Motion proxies require visual interpretation.')
    compact(out/'plan.json',plan)
    live = dict(status='running',rows=[],tasks=cases,arms=ARMS)
    compact(out/'live.json',live)
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    guard=Guard()
    data,mean,std,cal=load_data(old)
    state=torch.load(verify(plan['model']['checkpoint']),map_location='cpu',weights_only=True)
    model,diffusion,_,encoder,original,_,backbone=convert_loaded_model(load_ric_model(SimpleNamespace(common=old['common'],mean=mean,std=std),state,'cuda:0'),state)
    guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original).eval()
    evaluator,vectorizer=load_evaluator(old,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(old['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    cached={}
    for arm in ('m1','strong'):
        pp=read(HISTORY/'full-m1-20261012-20261112/passes'/(arm+'.json'))
        cached[arm]={r['motion_id']:r for r in pp['rows']}
    with np.load(verify(old['text_cache'])) as z:
        text_vectors=dict(zip(z['ids'].tolist(),z['text'].copy()))
    for task in cases:
        mid,group=task['motion_id'],task['group']
        item=data[mid]
        _,y=batch_inputs([configured(dict(item,text=task['caption']),'head',inference=True)],
                         [dict(text_present=True,imu_present=True)],'cuda:0')
        with torch.no_grad():
            y['text_embed']=(torch.from_numpy(text_vectors[mid])[None,None].cuda() if group=='native' else model.encode_text([task['caption']]))
            y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode='none')
        del y['imu'],y['imu_reference']
        y.update(imu_control_mode='none',imu_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
        expected=old['noise_ids']['20261012-20261112'][mid]
        for arm in ARMS[group]:
            trace=[]
            if group=='native' and arm in cached:
                row=cached[arm][mid]
                assert row['random_plan_id']==expected and row['checkpoint']==plan['model']['checkpoint']
                with np.load(verify(row['source'])) as z:
                    f=z['normalized_humanml263'][0,:,0].T.copy()
                    motion=z['motion'][0].copy()
                source=row['source']
            else:
                feedback=controller(arm,dict(timestamps=item['timestamps'],orientation=item['orientation'][:,4],
                    acceleration=item['acceleration'][:,4],lever=cal['lever_m'][4],mean=mean,std=std,device='cuda:0',
                    tolerance_m_s2=cal['thresholds_m_s2'][4],**{k:v for k,v in old['settings'].items() if k!='feedback_steps'}))
                restore=feedback.bind(guided) if hasattr(feedback,'bind') else None
                scale=1. if arm=='weak_text' else 2.5
                try:
                    pred,noise=sample_feedback_ddpm(guided,diffusion,y=dict(y,text_scale=scale,joint_scale=scale),lengths=y['lengths'],
                        case_ids=['publication-head-val-'+mid],sample_seed=20261112,backbone_id=old['common']['backbone']['sha256'],feedback=feedback,run_guard=guard)
                finally:
                    if restore:guided._run_branches=restore
                assert noise[0]['random_plan_id']==expected
                f=pred[0,:,0].T.cpu().numpy()
                motion=backbone.decode_motion(pred)[0].detach().cpu().numpy()
                trace=feedback.trace if feedback else []
                path=out/'features'/arm/(task['task_id']+'.npz')
                path.parent.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(path,normalized=f)
                source=artifact(path)
            np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),motion,atol=2e-5,rtol=0)
            metrics,curves,positions=edited_metrics(motion,item,cal)
            text,emb=co_embeddings(evaluator,vectorizer,[task],[f],means,guard)
            metrics['matching_score']=float(np.linalg.norm(text-emb))
            wrist=motion[:,21]-motion[:,17]
            metrics['wrist_speed']=float(np.linalg.norm(np.diff(wrist,axis=0)*20,axis=1).mean())
            metrics['wrist_above_elbow']=float(np.mean(motion[:,21,1]>motion[:,19,1]))
            case=dict(motion=motion.tolist(),metrics=metrics,sensor_curves=curves,sensor_positions=positions.tolist(),trace=trace,source=source,noise_id=expected)
            compact(out/arm/(task['task_id']+'.json'),case)
            live['rows'].append(dict(task_id=task['task_id'],group=group,mid=mid,arm=arm,metrics=metrics))
            compact(out/'live.json',live)
    live.update(status='completed',denoiser_calls=guard.calls)
    compact(out/'live.json',live)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id',choices=['paired-challenges-20261120-v1','paired-challenges-20261120-v2'])
    out=ROOT/'outputs/itm_rework/analysis'/parser.parse_args().run_id
    with open('/tmp/itm-b0-GPU-43c2f925-db05-c655-bb46-25196d0627d6.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run(out)
        except Exception as error:
            if (out/'live.json').exists() and not isinstance(error,FileExistsError):
                live=read(out/'live.json')
                live.update(status='failed',error=str(error))
                compact(out/'live.json',live)
            raise
