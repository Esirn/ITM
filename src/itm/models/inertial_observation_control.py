"""Observation-space prototype, not integrated into the motion sampler.

The linear map matches ITM's calibrated conditional acceleration operator.
Observed orientation is side information; this is not an independent sensor
rotation model. The proximal/projection primitives act on world positions;
whole-body and HumanML feature consistency are not guaranteed by this core.
"""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,Slerp


@dataclass(frozen=True)
class ConditionalAcceleration:
    matrix: np.ndarray
    orientation_term: np.ndarray
    valid: np.ndarray

    def predict(self,positions):
        p=np.asarray(positions,dtype=np.float64)
        if p.shape!=self.orientation_term.shape:raise ValueError('Complete(T,3) positions required')
        return self.matrix@p+self.orientation_term

    def torch_predict(self,positions):
        import torch
        if positions.shape!=self.orientation_term.shape:raise ValueError('Complete(T,3) positions required')
        a=torch.as_tensor(self.matrix,device=positions.device,dtype=positions.dtype)
        b=torch.as_tensor(self.orientation_term,device=positions.device,dtype=positions.dtype)
        return a@positions+b

    def feedback(self,positions,observed_acceleration,relative_damping=1e-3):
        """Proximal observation correction, leaving the linear nullspace free.

        It does not estimate true initial velocity or repair whole-body motion.
        The nullspace component is inherited from the provided generation.
        """
        p=np.asarray(positions,dtype=np.float64);y=np.asarray(observed_acceleration,dtype=np.float64)
        if p.shape!=self.orientation_term.shape or y.shape!=p.shape:raise ValueError('Equal(T,3) arrays required')
        a=self.matrix[self.valid];r=self.predict(p)[self.valid]-y[self.valid]
        return p-self._lift(a,r,relative_damping)

    def preserve_update(self,delta,relative_damping=1e-3):
        """Softly remove the measurement-changing component of a position edit.

        Exact measurement-preserving updates pass unchanged. Positive damping
        trades exact projection for stability; no hard invariance is claimed.
        """
        d=np.asarray(delta,dtype=np.float64)
        if d.shape!=self.orientation_term.shape:raise ValueError('(T,3) edit required')
        a=self.matrix[self.valid]
        return d-self._lift(a,a@d,relative_damping)

    @staticmethod
    def _lift(a,residual,relative_damping):
        if not np.isfinite(relative_damping) or relative_damping<=0:raise ValueError('Positive finite damping required')
        gram=a@a.T;scale=float(np.trace(gram)/len(gram))
        return a.T@np.linalg.solve(gram+np.eye(len(gram))*max(scale,1.)*relative_damping,residual)


def build_conditional_acceleration(timestamps,observed_orientation,lever):
    """20Hz positions -> cubic30 + SLERP mount -> smooth5 D2 -> linear20.

    Real timestamps are kept; only the original supported terminal clamp of
    the calibrated operator is used. No generated extra endpoint or GT pose.
    """
    t,r,ell=[np.asarray(v,dtype=np.float64) for v in [timestamps,observed_orientation,lever]]
    if t.ndim!=1 or len(t)<7 or r.shape!=(len(t),3,3) or ell.shape!=(3,):raise ValueError('Complete times,rotations,fixed lever required')
    if not all(np.isfinite(v).all() for v in [t,r,ell]):raise ValueError('Finite observations required')
    np.testing.assert_allclose(np.diff(t),.05,atol=2e-6,rtol=0)
    np.testing.assert_allclose(r@r.swapaxes(-1,-2),np.broadcast_to(np.eye(3),r.shape),atol=2e-5,rtol=0)
    np.testing.assert_allclose(np.linalg.det(r),1.,atol=2e-5,rtol=0)
    t=t-t[0];clock=np.arange(int(np.ceil(t[-1]*30-1e-9))+1,dtype=np.float64)/30;inside=np.clip(clock,t[0],t[-1]);n=len(clock)
    cubic=CubicSpline(t,np.eye(len(t)),axis=0,bc_type='natural')(inside)
    difference=np.zeros((n,n))
    for i in range(1,n-1):difference[i,i-1:i+2]=[900.,-1800.,900.]
    padded=np.pad(difference,((2,2),(0,0)),mode='edge');smooth=np.stack([padded[i:i+5].mean(0) for i in range(n)])
    interp=np.column_stack([np.interp(t,clock,np.eye(n)[:,i]) for i in range(n)])
    matrix=interp@smooth@cubic
    rotation30=Slerp(t,Rotation.from_matrix(r))(inside).as_matrix()
    term=interp@smooth@np.einsum('tij,j->ti',rotation30,ell)
    valid=np.ones(len(t),dtype=bool);valid[:3]=False;valid[-3:]=False
    return ConditionalAcceleration(matrix,term,valid)


def decode_humanml263_functional(features,joints_num=22):
    """Differentiable RIC decoder without in-place state changes.

    Input is unnormalized(...,T,263). This matches the trusted position
    decoder, not an SMPL orientation decoder or a feature re-encoder.
    """
    import torch
    x=features
    if x.ndim<2 or x.shape[-1]!=263 or joints_num!=22:raise ValueError('HumanML263/22 joints required')
    angle=torch.cumsum(torch.cat([torch.zeros_like(x[...,:1,0]),x[...,:-1,0]],dim=-1),dim=-1)
    zero=torch.zeros_like(angle);q=torch.stack([torch.cos(angle),zero,-torch.sin(angle),zero],dim=-1)
    def rotate(quat,vector):
        v=quat[...,1:];uv=torch.cross(v,vector,dim=-1);uuv=torch.cross(v,uv,dim=-1)
        return vector+2*(quat[...,:1]*uv+uuv)
    velocity=torch.stack([x[...,1],zero,x[...,2]],dim=-1)
    velocity=torch.cat([torch.zeros_like(velocity[...,:1,:]),velocity[...,:-1,:]],dim=-2)
    root_integrated=torch.cumsum(rotate(q,velocity),dim=-2)
    root=torch.stack([root_integrated[...,0],x[...,3],root_integrated[...,2]],dim=-1)
    local=x[...,4:67].reshape(x.shape[:-1]+(21,3))
    qr=q[...,None,:].expand(local.shape[:-1]+(4,));body=rotate(qr,local)
    body=torch.stack([body[...,0]+root[...,None,0],body[...,1],body[...,2]+root[...,None,2]],dim=-1)
    return torch.cat([root[...,None,:],body],dim=-2)


def damped_tangent_projection(delta,jacobian,relative_damping=1e-3):
    """Soft first-order projection in the generated representation.

    J is dH/decode(normalized_motion), not a generic cosine between modality
    vectors. A finite nonlinear update must be checked again against H.
    """
    import torch
    if jacobian.ndim!=2 or jacobian.shape[1]!=delta.numel():raise ValueError('Jacobian input dimension mismatch')
    if not np.isfinite(relative_damping) or relative_damping<=0:raise ValueError('Positive damping required')
    j=jacobian;d=delta.reshape(-1);gram=j@j.T;scale=torch.diagonal(gram).mean().clamp_min(1.)
    system=gram+torch.eye(len(gram),device=j.device,dtype=j.dtype)*relative_damping*scale
    return (d-j.T@torch.linalg.solve(system,j@d)).reshape(delta.shape)
