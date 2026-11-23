"""Native512D IMU control for a frozen MotionLab; no trajectory hints."""
import hashlib
import numpy as np
import torch
from itm.models.mdm_imu_control import MDMIMUControlConfig,make_imu_control_encoder


def flow_timestep(seed,exposure):
    return int.from_bytes(hashlib.sha256(f'motionlab-flow:{seed}:{exposure}'.encode()).digest()[:8],'little')%1001


def addressed_seed(model_sha,sampling_seed,motion_id):
    return int.from_bytes(hashlib.sha256(f'publication-motionlab:{model_sha}:{sampling_seed}:{motion_id}'.encode()).digest()[:8],'little')%(2**63-1)


def convert_features(values,source_mean,source_std,target_mean,target_std):
    return (values*source_std+source_mean-target_mean)/target_std


def make_adapter(config=None):
    config=config or MDMIMUControlConfig(encoder_variant='ordered_concat',null_mode='strict',time_encoding='physical_sinusoidal',reference_mode='none')
    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__();self.encoder=make_imu_control_encoder(config);self.output=torch.nn.Linear(config.latent_dim,config.latent_dim)
            torch.nn.init.zeros_(self.output.weight);torch.nn.init.zeros_(self.output.bias);self.output.bias.requires_grad_(False)
        def forward(self,imu,sensors,valid,times,present):
            encoded,presence=self.encoder(imu,sensors,valid,timestamps=times,condition_present=present,return_presence=True)
            tokens=self.output(encoded);tokens=torch.where(valid[...,None]&presence[:,None,None],tokens,0)
            return tokens,presence
    return Adapter()


def velocity(model,noisy,timestep,text,empty,tokens=None,present=True,text_scale=5.75):
    """Missing IMU takes the native2-branch text route, including instructions."""
    length=noisy.shape[1];active=tokens is not None and bool(present)
    names=['uncond','text','hint','text_hint'] if active else ['uncond','text']
    instructions=torch.cat([model.instructions[n] for n in names],0)
    sources=[empty,text,empty,text] if active else [empty,text]
    kwargs=dict(instructions=instructions,hidden_states=torch.cat([noisy]*len(names)),timestep=timestep,
        text=tuple(torch.cat([t[i] for t in sources],0) for i in range(len(text))),
        text_lengths=[0,77,0,77] if active else [0,77],target_lengths=[length]*len(names),target_lengths_z=[length]*len(names),return_dict=False)
    if active:
        zeros=torch.zeros_like(tokens);mask=torch.ones((1,length),device=tokens.device,dtype=torch.bool)
        kwargs.update(hint=torch.cat([zeros,zeros,tokens,tokens]),hint_lengths=torch.cat([~mask,~mask,mask,mask]))
    prediction=model.denoiser(**kwargs)[0];parts=prediction.chunk(len(names))
    if not active:return parts[0]+text_scale*(parts[1]-parts[0])
    a,b,c,d=parts
    return a+text_scale*(b-a)+(c-a)+(d-b-c+a)


def sample(model,text,empty,length,seed,tokens=None,present=True,steps=201,text_scale=5.75):
    device=next(model.parameters()).device;generator=torch.Generator(device=device).manual_seed(seed)
    noisy=torch.randn((1,length,263),generator=generator,device=device)
    model.scheduler.set_timesteps(num_inference_steps=steps,device=device);calls=0
    for timestep in model.scheduler.timesteps.to(torch.int32):
        if timestep==0:continue
        result=velocity(model,noisy,timestep,text,empty,tokens,present,text_scale)
        noisy=model.scheduler.step(result,timestep,noisy,return_dict=False)[0];calls+=1
    return noisy,calls
