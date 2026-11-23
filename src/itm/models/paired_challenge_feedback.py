"""Sampling candidates for a head IMU and editable full-body text."""
import torch

from itm.models.inertial_sampling_feedback_20261105 import InertialPredictionFeedback
from itm.models.observable_text_feedback_20261106 import ObservableTextFeedback


class SmoothObservationFeedback(InertialPredictionFeedback):
    """Penalize the third derivative of the applied world displacement."""
    def __init__(self, *, smoothing_seconds=.025, **kwargs):
        super().__init__(mode='translation', **kwargs)
        t = torch.as_tensor(kwargs['timestamps'], dtype=self.a.dtype, device=self.a.device)
        dt = torch.diff(t)
        if not torch.allclose(dt, torch.full_like(dt, .05), atol=1e-5, rtol=0):
            raise ValueError('This development probe requires the 20 Hz motion grid.')
        eye = torch.eye(len(t), dtype=self.a.dtype, device=self.a.device)
        jerk = torch.diff(eye, n=3, dim=0) / .05**3
        damping = kwargs['relative_damping'] * max(1., float(self.a.square().sum() / len(self.a)))
        gram = self.a.T @ self.a + damping * eye + smoothing_seconds**2 * (jerk.T @ jerk)
        self.lift = torch.linalg.solve(gram, self.a.T)


class AnchoredTextFeedback(ObservableTextFeedback):
    """Apply the same CFG text increment to a measurement-corrected IMU branch."""
    def __init__(self, *, protect_increment, **kwargs):
        super().__init__(mode='m2', **kwargs)
        self.protect_increment = protect_increment

    def __call__(self, prediction, timestep):
        if not self.enabled:
            return prediction
        if self.reference is None or self.reference[0] != timestep:
            raise ValueError('Missing same-step IMU-only branch')
        raw_reference = self.reference[1]
        anchor = self._m1(raw_reference, timestep, 'imu_anchor')
        proposal = prediction + (anchor - raw_reference)
        if not self.protect_increment:
            return proposal
        self.reference = (timestep, anchor)
        return super().__call__(proposal, timestep)
