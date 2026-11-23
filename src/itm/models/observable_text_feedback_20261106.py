"""Candidate finite-observation envelope for conditional-text updates.

This is a branch-relative inference heuristic, not a semantic-conflict detector
or a guarantee of full-IMU/whole-body physical validity. Frozen models stay fixed.
"""
from __future__ import annotations
import numpy as np
import torch
from itm.models.inertial_observation_control import decode_humanml263_functional
from itm.models.inertial_sampling_feedback_20261105 import (
    InertialPredictionFeedback, apply_world_displacement, FEEDBACK_STEPS,
)


class ObservableTextFeedback:
    def __init__(self, *, mode, enabled=True, **kwargs):
        if mode not in ('m1_double', 'm2', 'm1_m2'):
            raise ValueError('Unknown observable-text candidate')
        self.mode, self.enabled = mode, bool(enabled)
        self.trace = []
        self.reference = None
        self.core = InertialPredictionFeedback(mode='translation', **kwargs) if self.enabled else None

    def bind(self, guided):
        """Cache the already-computed IMU-only branch at selected clean steps."""
        original = guided._run_branches
        def run(x, timesteps, branches):
            result = original(x, timesteps, branches)
            step = int(timesteps[0])
            if self.enabled and step in FEEDBACK_STEPS and self.mode != 'm1_double':
                if len(result) != 4 or len(x) != 1:
                    raise ValueError('Four cached factorized x0 branches required')
                self.reference = (step, result[2].detach())
            return result
        guided._run_branches = run
        return original

    def _m1(self, prediction, timestep, stage):
        result = self.core(prediction, timestep)
        self.trace.append(dict(self.core.trace[-1], stage=stage))
        return result

    def __call__(self, prediction, timestep):
        if not self.enabled:
            return prediction
        if self.mode == 'm1_double':
            return self._m1(self._m1(prediction, timestep, 'm1_first'), timestep, 'm1_second')
        if self.reference is None or self.reference[0] != int(timestep):
            raise ValueError('Matching same-state IMU-only prediction required')
        current = self._m1(prediction, timestep, 'm1') if self.mode == 'm1_m2' else prediction
        c = self.core
        f = current[0, :, 0].T.double()*c.std+c.mean
        ref = self.reference[1][0, :, 0].T.double()*c.std+c.mean
        p, rp = (decode_humanml263_functional(x)[:,15] for x in (f,ref))
        residual = c.a@p+c.b-c.observed
        reference_residual = c.a@rp+c.b-c.observed
        norm = torch.linalg.vector_norm(residual,dim=-1)
        allowed = torch.linalg.vector_norm(reference_residual,dim=-1).clamp_min(c.tolerance)
        excess = (norm-allowed).clamp_min(0.)
        before = float(norm.square().mean().sqrt())
        before_excess = float(excess.square().mean().sqrt())
        record = dict(stage='m2',timestep=int(timestep),applied=False,
            before_RMSE_m_s2=before,after_RMSE_m_s2=before,displacement_max_m=0.,
            IMU_only_RMSE_m_s2=float(reference_residual.square().sum(-1).mean().sqrt()),
            interference_frame_fraction=float((excess>1e-12).double().mean()),
            before_excess_RMS_m_s2=before_excess,after_excess_RMS_m_s2=before_excess,
            backtracking_trials=0)
        if c.strength == 0 or not torch.any(excess>1e-12):
            self.trace.append(record)
            return current
        # Only the part outside the reference/tolerance envelope is requested.
        target_change = residual*(excess/norm.clamp_min(1e-12))[:,None]
        delta = -c.strength*(c.lift@target_change)
        delta = delta-delta[:1]
        scale = min(1.,c.cap/max(float(torch.linalg.vector_norm(delta,dim=-1).max()),1e-12))
        delta = delta*scale
        amplification = np.sqrt(3.)*float(c.a.abs().sum(-1).max())
        # Fixed finite-update safeguard; samples are never rejected/selected.
        for attempt in range(6):
            change = delta*(.5**attempt)
            raw = apply_world_displacement(f,change,mode='translation')
            result = ((raw-c.mean)/c.std).T[None,:,None].to(current)
            saved = result[0,:,0].T.double()*c.std+c.mean
            q = decode_humanml263_functional(saved)[:,15]
            after_residual = c.a@q+c.b-c.observed
            after_norm = torch.linalg.vector_norm(after_residual,dim=-1)
            after = float(after_norm.square().mean().sqrt())
            after_excess = float((after_norm-allowed).clamp_min(0.).square().mean().sqrt())
            roundtrip = float((q-p-change).abs().max())
            tolerance = amplification*roundtrip+1e-8
            record['backtracking_trials'] = attempt+1
            if not torch.isfinite(result).all() or roundtrip>2e-5:
                raise FloatingPointError('Observation-envelope representation mapping')
            if after<=before+tolerance and after_excess<=before_excess+tolerance:
                record.update(applied=True,after_RMSE_m_s2=after,
                    after_excess_RMS_m_s2=after_excess,
                    displacement_max_m=float(torch.linalg.vector_norm(change,dim=-1).max()),
                    head_displacement_roundtrip_max_error_m=roundtrip,cap_scale=scale)
                self.trace.append(record)
                return result
        record['reason'] = 'finite_step_kept_original'
        self.trace.append(record)
        return current
