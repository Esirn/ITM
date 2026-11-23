import pytest
from mdm_ric_only_runtime import ForbiddenSMPLRotation, validate_scope


def test_ric_only_guard_accepts_only_the_used_representation_and_objective():
    options = dict(dataset='humanml', data_rep='hml_vec', predict_xstart=True)
    validate_scope(options)
    for changed in [dict(data_rep='rot6d'), dict(dataset='amass'), dict(lambda_rcxyz=1), dict(lambda_vel=1), dict(lambda_fc=1)]:
        with pytest.raises(ValueError): validate_scope(dict(options, **changed))


def test_unused_smpl_paths_fail_explicitly_without_parameters_or_buffers():
    guard = ForbiddenSMPLRotation('cpu')
    assert not list(guard.smpl_model.parameters()) and not list(guard.smpl_model.buffers())
    guard.smpl_model.eval().to('cpu'); guard.smpl_model.train(False)
    with pytest.raises(RuntimeError, match='Rotation2xyz is forbidden'): guard(None)
    assert guard.calls == 1
    with pytest.raises(RuntimeError, match='SMPL execution is forbidden'): guard.smpl_model(None)
