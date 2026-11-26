"""Position-space sampling feedback from two independently observed forearms."""
import torch

from itm.models.inertial_observation_control import decode_humanml263_functional
from itm.models.inertial_sampling_feedback_20261105 import apply_world_displacement, rotate, root_quaternion
from itm.models.paired_challenge_feedback import SmoothObservationFeedback


def arm_offsets(pose, proposals, cap):
    """Rotate each elbow/wrist pair about its shoulder, with bounded displacement."""
    offsets = torch.zeros_like(pose)
    for side, proposal in enumerate(proposals):
        shoulder, elbow, wrist = 16 + side, 18 + side, 20 + side
        upper = pose[:, elbow] - pose[:, shoulder]
        hand = pose[:, wrist] - pose[:, shoulder]
        target = upper + proposal
        cross = torch.linalg.cross(upper, target)
        sine = cross.norm(dim=-1, keepdim=True)
        cosine = (upper * target).sum(-1, keepdim=True)
        # Collinear inputs have no identifiable turning axis. Keep that frame.
        axis = cross / sine.clamp_min(1e-12)
        radius = torch.maximum(upper.norm(dim=-1, keepdim=True), hand.norm(dim=-1, keepdim=True))
        limit = 2 * torch.asin((cap / (2 * radius.clamp_min(1e-12))).clamp(max=1))
        angle = torch.where(sine > 1e-12, torch.minimum(torch.atan2(sine, cosine), limit), 0.)
        half = angle / 2
        rotation = torch.cat([half.cos(), half.sin() * axis], dim=-1)
        for joint, vector in ((elbow, upper), (wrist, hand)):
            offsets[:, joint] = rotate(rotation, vector) - vector
    return offsets


class DualForearmFeedback:
    def __init__(self, mode, item, calibration, mean, std, device):
        if mode not in ('shared', 'local'):
            raise ValueError(mode)
        self.mode = mode
        self.sites = [SmoothObservationFeedback(
            timestamps=item['timestamps'], orientation=item['orientation'][:, side],
            acceleration=item['acceleration'][:, side], lever=calibration['lever_m'][side],
            tolerance_m_s2=calibration['thresholds_m_s2'][side], mean=mean, std=std,
            strength=.25, relative_damping=.001, smoothing_seconds=.025,
            max_displacement_m=.05, device=device) for side in range(2)]
        self.trace = []

    def __call__(self, prediction, timestep):
        first = self.sites[0]
        f = prediction[0, :, 0].T.double() * first.std + first.mean
        pose = decode_humanml263_functional(f)
        proposals, gates = [], []
        for side, site in enumerate(self.sites):
            residual = site.a @ pose[:, 18 + side] + site.b - site.observed
            active = float(torch.quantile(residual.norm(dim=-1), .95)) > site.tolerance
            d = -site.strength * (site.lift @ residual) if active else torch.zeros_like(pose[:, 0])
            proposals.append(d - d[:1])
            gates.append(active)
        entry = dict(step=int(timestep), active=gates)
        if not any(gates):
            self.trace.append(dict(entry, max_m=0.))
            return prediction
        if self.mode == 'shared':
            d = (proposals[0] + proposals[1]) / 2
            d = d * (first.cap / d.norm(dim=-1).max().clamp_min(1e-12)).clamp(max=1)
            updated = apply_world_displacement(f, d, mode='translation')
            offsets = d[:, None].expand_as(pose)
        else:
            offsets = arm_offsets(pose, proposals, first.cap)
            q = root_quaternion(f)[:, None]
            updated = f.clone()
            updated[:, 4:67] += rotate(q.expand(-1, 21, -1), offsets[:, 1:]).flatten(1)
            updated[:-1, 193:259] += rotate(q[:-1].expand(-1, 22, -1), offsets.diff(dim=0)).flatten(1)
        result = ((updated - first.mean) / first.std).T[None, :, None].to(prediction)
        actual = decode_humanml263_functional(result[0, :, 0].T.double() * first.std + first.mean)
        error = float((actual - pose - offsets).abs().max())
        maximum = float(offsets.norm(dim=-1).max())
        if not torch.isfinite(result).all() or error > 2e-5 or maximum > first.cap + 1e-7:
            raise FloatingPointError(f'Invalid geometry at {timestep}: {error=}, {maximum=}')
        self.trace.append(dict(entry, max_m=maximum, roundtrip_error_m=error))
        return result
