"""Explicit HumanML263-only loader; unused SMPL execution always raises."""
import os
import sys
from itm.models.mdm_correction import ROOT, read, verify
from itm.models.torch_frame_baseline import require_torch


class ForbiddenSMPLRotation:
    def __init__(self, device, dataset='humanml'):
        torch = require_torch()
        if dataset != 'humanml': raise ValueError('The RIC guard is HumanML-only')
        self.device, self.dataset, self.calls = device, dataset, 0

        class ForbiddenSMPL(torch.nn.Module):
            def forward(self, *args, **kwargs):
                raise RuntimeError('SMPL execution is forbidden in the HumanML RIC-only runtime')

        # MDM._apply/train touch this otherwise unused object.
        self.smpl_model = ForbiddenSMPL()

    def __call__(self, *args, **kwargs):
        self.calls += 1
        raise RuntimeError('Rotation2xyz is forbidden; decode HumanML263 with recover_from_ric')


def validate_scope(options):
    if options.get('dataset') != 'humanml' or options.get('data_rep') != 'hml_vec' or not options.get('predict_xstart'):
        raise ValueError('RIC-only loading requires HumanML hml_vec x0 prediction')
    if any(options.get(key, 0) for key in ('lambda_rcxyz', 'lambda_vel', 'lambda_fc')):
        raise ValueError('RIC-only loading forbids SMPL-dependent auxiliary objectives')


def load_ric_model(package, state, device):
    from train_mdm_imu_control import _legacy_compatibility
    from run_mdm_correction_worker import load_model
    options = read(verify(package.common['training_input_provenance']['payload']['artifacts']['mdm_args']))
    validate_scope(options); _legacy_compatibility()
    runtime = ROOT/'outputs/mdm/runtime_root'; sys.path.insert(0, str(runtime))
    import model.mdm as implementation
    original = implementation.Rotation2xyz
    try:
        implementation.Rotation2xyz = ForbiddenSMPLRotation
        values = load_model(package, state, device)
    finally:
        implementation.Rotation2xyz = original
    model = values[0]
    assert model.data_rep == 'hml_vec' and model.njoints == 263 and model.rot2xyz.calls == 0
    assert not any('rot2xyz' in key or 'smpl' in key.lower() for key in model.state_dict())
    model._publication_ric_only = True
    return values
