import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from itm.models.inertial_observation_control import build_conditional_acceleration,decode_humanml263_functional,damped_tangent_projection
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration


def fixture():
    t=(np.arange(81)/20).astype(np.float32);r=Rotation.from_euler('xyz',np.column_stack([np.sin(t)*.1,t*.2,np.cos(t)*.05])).as_matrix();ell=[.001,.2,-.03]
    p=np.column_stack([t*.3,np.sin(2*t)*.1,t*t*.02]);return t,r,ell,p


def test_matrix_matches_independent_calibrated_scipy_operator():
    t,r,ell,p=fixture();op=build_conditional_acceleration(t,r,ell)
    reference,mask=reconstruct_acceleration(p,r,t,ell,'joint_cubic_slerp30')
    np.testing.assert_allclose(op.predict(p),reference,atol=2e-10,rtol=0);np.testing.assert_array_equal(mask,op.valid)


def test_unknown_affine_translation_is_not_invented_or_pinned():
    t,r,ell,p=fixture();op=build_conditional_acceleration(t,r,ell);shift=np.array([7.,-4.,2.])+t[:,None].astype(float)*np.array([.8,-.1,.2])
    a=op.predict(p)
    np.testing.assert_allclose(op.predict(p+shift)[op.valid],a[op.valid],atol=1e-9,rtol=0)
    wrong=p+np.column_stack([np.sin(t)*.07,np.cos(t)*.1,t*0])
    fixed=op.feedback(wrong,a);shifted=op.feedback(wrong+shift,a)
    np.testing.assert_allclose(shifted-fixed,shift,atol=1e-9,rtol=0)


def test_feedback_reduces_observation_error_without_GT_positions():
    t,r,ell,p=fixture();op=build_conditional_acceleration(t,r,ell);y=op.predict(p);wrong=p+np.column_stack([np.sin(t*3)*.15,t*0,np.cos(t*2)*.1]);fixed=op.feedback(wrong,y)
    assert np.linalg.norm(op.predict(fixed)[op.valid]-y[op.valid])<np.linalg.norm(op.predict(wrong)[op.valid]-y[op.valid])


def test_compatible_text_edits_survive_and_conflicting_component_is_reduced():
    t,r,ell,p=fixture();op=build_conditional_acceleration(t,r,ell)
    free=np.ones_like(p)*.2+t[:,None].astype(float)*np.array([.1,.3,-.2])
    np.testing.assert_allclose(op.preserve_update(free),free,atol=1e-9,rtol=0)
    delta=np.column_stack([np.sin(t*3)*.2,t*0,np.cos(t)*.1]);filtered=op.preserve_update(delta)
    assert np.linalg.norm(op.matrix[op.valid]@filtered)<np.linalg.norm(op.matrix[op.valid]@delta)


def test_operator_is_differentiable_on_torch_positions():
    import torch
    t,r,ell,p=fixture();op=build_conditional_acceleration(t,r,ell);x=torch.tensor(p,dtype=torch.float64,requires_grad=True)
    prediction=op.torch_predict(x);prediction[op.valid].square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().max()>0
    np.testing.assert_allclose(prediction.detach().numpy(),op.predict(p),atol=2e-10,rtol=0)


def test_unknown_clock_and_nonpositive_damping_are_rejected():
    t,r,ell,p=fixture()
    with pytest.raises(AssertionError):build_conditional_acceleration(np.arange(len(t))*.1,r,ell)
    op=build_conditional_acceleration(t,r,ell)
    with pytest.raises(ValueError):op.preserve_update(p,relative_damping=0)


def test_functional_decoder_matches_trusted_RIC_and_has_finite_gradients():
    import torch
    from itm.data.humanml_torch import recover_from_ric_torch
    rng=np.random.RandomState(9);f=rng.randn(2,15,263).astype(np.float32)*.1
    x=torch.tensor(f,requires_grad=True);actual=decode_humanml263_functional(x)
    expected=recover_from_ric_torch(torch.tensor(f));torch.testing.assert_close(actual,expected,atol=2e-6,rtol=0)
    actual.square().mean().backward();assert x.grad is not None and torch.isfinite(x.grad).all()


def test_tangent_filter_uses_physical_jacobian_and_preserves_its_nullspace():
    import torch
    rng=np.random.RandomState(8);j=torch.tensor(rng.randn(7,12),dtype=torch.float64);d=torch.tensor(rng.randn(12),dtype=torch.float64)
    filtered=damped_tangent_projection(d,j)
    assert torch.linalg.norm(j@filtered)<torch.linalg.norm(j@d)
    _,_,vh=torch.linalg.svd(j,full_matrices=True);null=vh[-1]
    torch.testing.assert_close(damped_tangent_projection(null,j),null,atol=1e-10,rtol=0)


def test_measurement_jacobian_reaches_root_and_observed_RIC_but_not_other_body_RIC():
    import torch
    n=11;t=np.arange(n)/20;r=np.broadcast_to(np.eye(3),(n,3,3)).copy();op=build_conditional_acceleration(t,r,[0,.2,0])
    f=torch.zeros(n,263,dtype=torch.float64);f[:,3]=1.;f[:,4:67]=.1;f[:,0]=.01;f.requires_grad_(True)
    def measurement(x):return op.torch_predict(decode_humanml263_functional(x)[:,15])[op.valid].reshape(-1)
    j=torch.autograd.functional.jacobian(measurement,f,vectorize=True).reshape((n-6)*3,-1)
    assert torch.isfinite(j).all();view=j.reshape((n-6)*3,n,263)
    assert view[:,:,:4].abs().max()>0 and view[:,:,46:49].abs().max()>0
    assert not view[:,:,4:46].count_nonzero() and not view[:,:,49:].count_nonzero()
