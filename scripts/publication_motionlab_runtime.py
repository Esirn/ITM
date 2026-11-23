"""Version-pinned MotionLab loader and frozen-parameter digest; rfmotion environment."""
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
import torch
from itm.models.mdm_correction import verify


def parameter_digest(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        digest.update(name.encode());digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_backbone(plan):
    root=Path(plan['runtime_root']);os.chdir(root);sys.path.insert(0,str(root))
    from sample_motionlab_text import load_config,disable_unrelated_initializers,MinimalHumanMLDataModule
    from rfmotion.models.get_model import get_model
    cfg=load_config(root);disable_unrelated_initializers();data=MinimalHumanMLDataModule(root)
    assert not cfg.TRAIN.ABLATION.VAE and cfg.model.token_dim==512
    assert float(cfg.model.text_guidance_scale)==5.75 and cfg.model.scheduler.num_demo_steps==201
    model=get_model(cfg,data)
    state=torch.load(verify(plan['checkpoint']),map_location='cpu')['state_dict'];model.load_state_dict(state,strict=True);del state
    # The original text route does not use this layer. Native512 control bypasses the66D trajectory projection.
    model.denoiser.hint_embed1=torch.nn.Identity();model.to('cuda:0');model.eval()
    for p in model.parameters():p.requires_grad_(False)
    assert model.denoiser.token_dim==512
    return model,data
