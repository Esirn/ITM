"""Bounded common translation plus differential shoulder turns in position space."""
import torch

from itm.models.dual_forearm_feedback import DualForearmFeedback, arm_offsets
from itm.models.inertial_observation_control import decode_humanml263_functional
from itm.models.inertial_sampling_feedback_20261105 import apply_world_displacement, rotate, root_quaternion


def split_correction(pose, left, right, cap):
    common = (left + right) / 2
    difference = (left - right) / 2
    common = common * (cap / common.norm(dim=-1).max().clamp_min(1e-12)).clamp(max=1)
    remaining = (cap - common.norm(dim=-1, keepdim=True)).clamp_min(0)
    local = arm_offsets(pose, (difference, -difference), remaining)
    return common, local


class CommonDifferentialFeedback(DualForearmFeedback):
    def __init__(self, item, calibration, mean, std, device):
        super().__init__('shared', item, calibration, mean, std, device)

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
        common, local = split_correction(pose, *proposals, first.cap)
        updated = apply_world_displacement(f, common, mode='translation')
        q = root_quaternion(f)[:, None]
        updated[:, 4:67] += rotate(q.expand(-1, 21, -1), local[:, 1:]).flatten(1)
        updated[:-1, 193:259] += rotate(q[:-1].expand(-1, 22, -1), local.diff(dim=0)).flatten(1)
        result = ((updated - first.mean) / first.std).T[None, :, None].to(prediction)
        actual = decode_humanml263_functional(result[0, :, 0].T.double()*first.std + first.mean)
        expected = common[:, None] + local
        error = float((actual - pose - expected).abs().max())
        maximum = float((actual - pose).norm(dim=-1).max())
        if not torch.isfinite(result).all() or error > 2e-5 or maximum > first.cap + 2e-5:
            raise FloatingPointError(f'Combined feedback geometry error: {error=}, {maximum=}')
        self.trace.append(dict(entry, max_m=maximum, common_max_m=float(common.norm(dim=-1).max()),
                               local_max_m=float(local.norm(dim=-1).max()), roundtrip_error_m=error))
        return result
