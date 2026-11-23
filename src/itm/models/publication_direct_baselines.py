"""Small deterministic Text+IMU / IMU-only regressors for the common protocol."""
import math
import torch


def make_direct_model(include_text):
    class DirectTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_projection=torch.nn.Linear(78,256)
            self.text_projection=torch.nn.Linear(512,256,bias=False) if include_text else None
            layer=torch.nn.TransformerEncoderLayer(256,4,512,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
            self.encoder=torch.nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
            self.output_norm=torch.nn.LayerNorm(256)
            self.output_projection=torch.nn.Linear(256,263)

        def forward(self,imu,sensor_mask,frame_mask,timestamps,text):
            if imu.shape[-2:]!=(6,12) or sensor_mask.shape!=(len(imu),6):
                raise ValueError('Six12-dimensional slots and explicit sensor mask required')
            if frame_mask.shape!=imu.shape[:2] or timestamps.shape!=imu.shape[:2] or not frame_mask.any(-1).all():
                raise ValueError('Valid true-length frames and timestamps required')
            clean=torch.where(sensor_mask[:,None,:,None]&frame_mask[:,:,None,None],imu,0)
            flags=sensor_mask[:,None,:].expand(-1,imu.shape[1],-1).to(imu.dtype)
            hidden=self.input_projection(torch.cat((clean.flatten(2),flags),-1))
            seconds=torch.where(frame_mask,timestamps,0)
            if not torch.isfinite(seconds).all():raise ValueError('Finite timestamps required')
            frequency=torch.exp(torch.arange(0,256,2,device=imu.device,dtype=imu.dtype)*(-math.log(10000.)/256))
            phase=seconds[...,None]*frequency
            position=torch.empty_like(hidden);position[...,0::2]=phase.sin();position[...,1::2]=phase.cos()
            hidden=hidden+position
            if self.text_projection is not None:hidden=hidden+self.text_projection(text)[:,None]
            hidden=self.encoder(hidden,src_key_padding_mask=~frame_mask)
            output=self.output_projection(self.output_norm(hidden))
            return torch.where(frame_mask[...,None],output,0)
    return DirectTransformer()


def sequence_mse(prediction,target,mask):
    # Each complete clip has equal weight, independently of its duration.
    residual=torch.where(mask[...,None],prediction-target,0).square().mean(-1)
    return (residual.sum(-1)/mask.sum(-1)).mean()


def paired_models(seed):
    torch.manual_seed(seed);text=make_direct_model(True)
    torch.manual_seed(seed);imu=make_direct_model(False)
    imu.load_state_dict({k:v for k,v in text.state_dict().items() if not k.startswith('text_projection.')})
    return dict(simple_text_imu=text,simple_imu_only=imu)
