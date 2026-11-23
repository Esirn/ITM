"""Research-only clean-prediction feedback; no model weights are modified.

Translation feedback preserves pose geometry and the *existing* velocity-channel
residual. It does not certify contact, full263 consistency or sensor orientation.
The head-local comparison deliberately exposes the cost of changing one joint.
"""
from __future__ import annotations

import numpy as np
import torch

from itm.models.inertial_observation_control import (
    build_conditional_acceleration, decode_humanml263_functional,
)

FEEDBACK_STEPS = (400, 300, 200, 100, 50, 10, 0)
PARENTS = (0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def root_quaternion(features):
    angle = torch.cumsum(torch.cat((features.new_zeros(1), features[:-1, 0])), dim=0)
    z = torch.zeros_like(angle)
    return torch.stack((angle.cos(), z, angle.sin(), z), dim=-1)


def rotate(q, v):
    axis = q[..., 1:]
    uv = torch.cross(axis, v, dim=-1)
    return v + 2 * (q[..., :1] * uv + torch.cross(axis, uv, dim=-1))


def apply_world_displacement(features, delta, *, mode):
    """Map(T,3) physical displacements into unnormalized263 features.

    All modes keep root yaw and rotation6D channels. Velocity increments use
    the original HumanML convention: root velocity uses next-frame yaw, joint
    velocity uses current-frame yaw. The unobserved terminal velocity is kept.
    """
    if features.ndim != 2 or features.shape[1] != 263 or delta.shape != (len(features), 3):
        raise ValueError('Complete(T,263) features and(T,3) displacement required')
    if mode not in ('head_local', 'translation'):
        raise ValueError('Unknown correction space')
    q = root_quaternion(features)
    result = features.clone()
    offsets = torch.zeros((len(features), 22, 3), device=features.device, dtype=features.dtype)
    if mode == 'head_local':
        offsets[:, 15] = delta
        result[:, 46:49] += rotate(q, delta)
    else:
        # RIC fixes horizontal root origin. Inherit the generated initial pose;
        # subtract only a constant gauge, which changes no acceleration.
        delta = delta - delta[:1]
        offsets[:] = delta[:, None]
        root_increment = rotate(q[1:], delta[1:] - delta[:-1])
        result[:-1, 1:3] += root_increment[:, [0, 2]]
        result[:, 3] += delta[:, 1]
        local = result[:, 4:67].reshape(-1, 21, 3)
        local[:, :, 1] += delta[:, None, 1]
    qj = q[:-1, None].expand(-1, 22, -1)
    velocity_increment = rotate(qj, offsets[1:] - offsets[:-1]).reshape(-1, 66)
    result[:-1, 193:259] += velocity_increment
    return result


def representation_metrics(features):
    """Position/bone statistics and redundant velocity residual, no GT input."""
    f = features.double()
    p = decode_humanml263_functional(f)
    q = root_quaternion(f)[:-1, None].expand(-1, 22, -1)
    residual = f[:-1, 193:259].reshape(-1, 22, 3) - rotate(q, p[1:] - p[:-1])
    bones = torch.linalg.vector_norm(p[:, 1:] - p[:, PARENTS[1:]], dim=-1)
    return dict(velocity_channel_residual_RMSE_m_per_frame=float(residual.square().mean().sqrt()),
                bone_length_temporal_std_mean_m=float(bones.std(dim=0, unbiased=False).mean()),
                bone_length_min_m=float(bones.min()), bone_length_max_m=float(bones.max()))


class InertialPredictionFeedback:
    """Fixed train-calibrated conditional-acceleration proximal step.

    Inputs are actual supplied a/R/times, fixed train lever and normalization.
    No GT motion, trajectory, initial velocity or per-source body shape is used.
    """
    def __init__(self, *, timestamps, orientation, acceleration, lever, mean, std,
                 mode, device, strength=.25, max_displacement_m=.05,
                 relative_damping=1e-3, tolerance_m_s2=0.):
        if mode not in ('head_local', 'translation'):
            raise ValueError('Unknown feedback mode')
        values = (strength, max_displacement_m, relative_damping, tolerance_m_s2)
        if not all(np.isfinite(v) for v in values) or not 0 <= strength <= 1 or max_displacement_m <= 0 or relative_damping <= 0 or tolerance_m_s2 < 0:
            raise ValueError('Invalid feedback bounds')
        op = build_conditional_acceleration(timestamps, orientation, lever)
        a = op.matrix[op.valid]
        gram = a @ a.T
        damping = max(float(np.trace(gram) / len(gram)), 1.) * relative_damping
        lift = np.linalg.solve(gram + np.eye(len(gram))*damping, a).T
        tensor = lambda x: torch.as_tensor(x, device=device, dtype=torch.float64)
        self.a, self.b, self.lift = map(tensor, (a, op.orientation_term[op.valid], lift))
        self.valid = torch.as_tensor(op.valid, device=device)
        raw = np.asarray(acceleration)
        if raw.shape != (len(timestamps), 3) or not np.isfinite(raw).all():
            raise ValueError('Finite(T,3) supplied acceleration required')
        self.observed = tensor(raw[op.valid])
        self.mean, self.std = tensor(mean), tensor(std)
        if self.mean.shape != (263,) or self.std.shape != (263,) or not (self.std > 0).all():
            raise ValueError('Train normalization of263features required')
        self.mode, self.strength = mode, strength
        self.cap, self.tolerance = max_displacement_m, tolerance_m_s2
        self.trace = []

    def __call__(self, prediction, timestep):
        if prediction.shape != (1, 263, 1, len(self.valid)):
            raise ValueError('One true-length HumanML prediction required')
        f = prediction[0, :, 0].T.double()*self.std + self.mean
        p = decode_humanml263_functional(f)
        residual = self.a @ p[:, 15] + self.b - self.observed
        norms = torch.linalg.vector_norm(residual, dim=-1)
        before = float(norms.square().mean().sqrt())
        p95 = float(torch.quantile(norms, .95))
        if self.strength == 0 or p95 <= self.tolerance:
            self.trace.append(dict(timestep=int(timestep), applied=False, before_RMSE_m_s2=before,
                                   after_RMSE_m_s2=before, displacement_max_m=0.))
            return prediction
        delta = -self.strength * (self.lift @ residual)
        # Same gauge in both ablations, so their immediate head updates match.
        delta = delta - delta[:1]
        scale = min(1., self.cap / max(float(torch.linalg.vector_norm(delta, dim=-1).max()), 1e-12))
        delta = delta * scale
        updated = apply_world_displacement(f, delta, mode=self.mode)
        normalized = ((updated-self.mean)/self.std).T[None, :, None].to(prediction)
        # Check the actual saved representation after float32 quantization.
        saved = normalized[0, :, 0].T.double()*self.std+self.mean
        actual = decode_humanml263_functional(saved)
        remaining = self.a @ actual[:, 15] + self.b - self.observed
        head_error = float((actual[:, 15]-p[:, 15]-delta).abs().max())
        self.trace.append(dict(timestep=int(timestep), applied=True, before_RMSE_m_s2=before,
            after_RMSE_m_s2=float(remaining.square().sum(-1).mean().sqrt()),
            displacement_max_m=float(torch.linalg.vector_norm(delta, dim=-1).max()),
            cap_scale=scale, head_displacement_roundtrip_max_error_m=head_error))
        if not torch.isfinite(normalized).all() or head_error > 2e-5:
            raise FloatingPointError('Feedback representation mapping failed')
        return normalized


def sample_feedback_ddpm(model, diffusion, *, y, lengths, case_ids, sample_seed,
                         backbone_id, feedback=None, feedback_steps=FEEDBACK_STEPS,
                         run_guard=None, branch_examples_per_clip=4):
    """Same addressed1000-step DDPM; optionally replace predicted clean x0.

    Frozen sampler remains untouched. Posterior variance and every noise draw
    are retained; only the posterior mean is recomputed from corrected x0.
    """
    import hashlib
    import json
    from itm.data.random_plan import sampling_noise, VERSION
    from itm.models.mdm_sampling import slice_condition
    if model.training or len(lengths) != 1 or len(case_ids) != 1:
        raise ValueError('Single-clip eval sampling required')
    length = int(lengths[0])
    if not 7 <= length <= 196 or any(s < 0 or s >= diffusion.num_timesteps for s in feedback_steps):
        raise ValueError('Unsupported length or feedback schedule')
    item = slice_condition(y, 0, length, 1)
    shape = (1, model.njoints, model.nfeats, length)
    addresses = []
    def draw(step):
        value, metadata = sampling_noise(shape, backbone_id=backbone_id, case_id=str(case_ids[0]),
                                         sample_seed=int(sample_seed), step=step)
        addresses.append(metadata)
        return torch.from_numpy(value).to(lengths.device)
    with torch.no_grad():
        x = draw(-1)
        for step in reversed(range(diffusion.num_timesteps)):
            if run_guard:
                run_guard.before_denoise(case_ids[0], step, branch_examples_per_clip)
            t = torch.full((1,), step, device=x.device, dtype=torch.long)
            posterior = diffusion.p_mean_variance(model, x, t, clip_denoised=False, model_kwargs={'y':item})
            mean = posterior['mean']
            if feedback is not None and step in feedback_steps:
                corrected = feedback(posterior['pred_xstart'], step)
                if corrected is not posterior['pred_xstart']:
                    mean, _, _ = diffusion.q_posterior_mean_variance(x_start=corrected, x_t=x, t=t)
            x = mean
            if step:
                x = x + torch.exp(.5*posterior['log_variance'])*draw(step)
            if not torch.isfinite(x).all():
                raise FloatingPointError('Nonfinite correctedDDPM state')
            if run_guard:
                run_guard.check()
    payload = json.dumps(addresses, sort_keys=True, separators=(',',':')).encode()
    return x, [dict(random_plan_id=hashlib.sha256(payload).hexdigest(), version=VERSION,
        sampler='ddpm', steps=diffusion.num_timesteps, clip_denoised=False,
        noise_draws=addresses, timestep_map=list(getattr(diffusion,'timestep_map',range(diffusion.num_timesteps))),
        clean_feedback_steps=list(feedback_steps) if feedback is not None else [])]
