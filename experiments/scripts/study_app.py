"""Local, single-worker study pilot; start on loopback with uvicorn."""
import json, os, re, sys, time, uuid
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from typing import Literal
EXP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/'metrics'))
from device import check_stream
from itm.models.mdm_correction import ROOT,read,verify,encode_control
from itm.models.mdm_conditions import normalize_imu
from itm.data.transpose_placement import configured
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_controlnet_baseline import convert_loaded_model
from mdm_ric_only_runtime import load_ric_model
from run_mdm_correction_worker import batch_inputs
from itm.models.inertial_sampling_feedback_20261105 import sample_feedback_ddpm

app=FastAPI();lock=Lock();runtime=None
class Request(BaseModel):
    participant:str=Field(pattern=r'^[A-Za-z0-9_-]{1,32}$')
    task:Literal['A','B','C']
    condition:Literal['text','imu','both']
    caption:str=Field(default='',max_length=400)
    stream:dict|None=None
    frames:int=Field(default=80,ge=40,le=196)
    seeds:list[int]=Field(default_factory=lambda:[20261112,20261113])
    revision:int=Field(default=0,ge=0)

def init():
    global runtime
    if runtime is not None:return runtime
    p=read(ROOT/'docs/itm_rework/protocol/observable_text_night_20261106_v1/plan.json')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=p['preferred_gpu_uuid']:raise RuntimeError('Set CUDA_VISIBLE_DEVICES to the study GPU UUID')
    ds=read(verify(p['dataset']));mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
    state=torch.load(verify(p['model_by_seed']['20261012']['checkpoint']),map_location='cpu',weights_only=True)
    model,diff,_,enc,orig,_,back=convert_loaded_model(load_ric_model(SimpleNamespace(common=p['common'],mean=mean,std=std),state,'cuda:0'),state)
    guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=orig).eval()
    runtime=p,ds['normalization'],model,diff,enc,guided,back
    return runtime

def item(req,norm):
    n=req.frames;imu=req.condition!='text';t=np.arange(n,dtype=np.float32)/20
    a=np.zeros((n,6,3),np.float32);r=np.tile(np.eye(3,dtype=np.float32),(n,6,1,1))
    ref=normalize_imu(a,r,norm)
    if imu:
        stream=req.stream or {}
        if stream.get('frame')!='model_world' or stream.get('rotation_direction')!='segment_to_world' or stream.get('gravity_removed') is not True or stream.get('acceleration_units')!='m/s^2':raise ValueError('Import a calibrated model-world head stream')
        if not stream.get('mount_calibration_id') or not stream.get('clock_alignment_id'):raise ValueError('Missing mount/clock calibration identity')
        check_stream(stream)
        ts=np.array(stream['time_s']);ts=ts-ts[0]
        if len(ts)!=n or not np.allclose(t,ts,atol=1e-4,rtol=0):raise ValueError('Supply a synchronized 20 Hz segment matching the trial duration')
        t=ts.astype(np.float32);a[:,4]=stream['world_linear_acceleration_m_s2'];r[:,4]=stream['segment_to_world']
    if req.condition!='imu' and not req.caption.strip():raise ValueError('Enter an action description')
    return configured(dict(imu=normalize_imu(a,r,norm),reference=ref,timestamps=t,text=req.caption if req.condition!='imu' else ''),'head',inference=True)

@app.get('/')
def index():return FileResponse(EXP/'study.html')

@app.post('/generate')
def generate(req:Request):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}',req.participant) or not 1<=len(req.seeds)<=4 or len(set(req.seeds))!=len(req.seeds) or any(s<0 or s>=2**31 for s in req.seeds):raise HTTPException(422,'Invalid participant or candidate seeds')
    if not lock.acquire(blocking=False):raise HTTPException(409,'Generator busy')
    start=time.monotonic()
    try:
        plan,norm,model,diff,enc,guided,back=init()
        clip=item(req,norm);text=req.condition!='imu';imu=req.condition!='text'
        _,y=batch_inputs([clip],[dict(text_present=text,imu_present=imu)],'cuda:0')
        with torch.inference_mode():
            y['text_embed']=model.encode_text([clip['text']]);y['imu_control'],y['imu_condition_present']=encode_control(enc,y,mode='none')
            del y['imu'],y['imu_reference']
            y.update(imu_control_mode='none',text_scale=2.5,imu_scale=1.,joint_scale=2.5,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
            motions=[]
            for seed in req.seeds:
                # Fixed task/duration/seeds across revisions and conditions.
                f,noise=sample_feedback_ddpm(guided,diff,y=y,lengths=y['lengths'],case_ids=[f'authoring-{req.task}-{req.frames}'],sample_seed=seed,backbone_id=plan['common']['backbone']['sha256'])
                motions.append(dict(seed=seed,noise=noise[0]['random_plan_id'],motion=back.decode_motion(f)[0].cpu().numpy().tolist()))
        return dict(run=uuid.uuid4().hex,seconds=time.monotonic()-start,candidates=motions,checkpoint=plan['model_by_seed']['20261012']['checkpoint']['sha256'])
    except (ValueError,KeyError,TypeError) as e:raise HTTPException(422,str(e))
    finally:lock.release()
