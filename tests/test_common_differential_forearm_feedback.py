import torch

from itm.models.common_differential_forearm_feedback import split_correction
from itm.models.dual_forearm_feedback import arm_offsets


def test_pure_common_and_opposing_signals_reduce_to_existing_corrections():
    rng = torch.Generator().manual_seed(20261126)
    pose = torch.randn(40, 22, 3, generator=rng, dtype=torch.float64)
    delta = torch.randn(40, 3, generator=rng, dtype=torch.float64) * .04
    common, local = split_correction(pose, delta, delta, .05)
    torch.testing.assert_close(common, delta * (.05 / delta.norm(dim=-1).max()).clamp(max=1))
    torch.testing.assert_close(local, torch.zeros_like(local))
    common, local = split_correction(pose, delta, -delta, .05)
    torch.testing.assert_close(common, torch.zeros_like(common))
    torch.testing.assert_close(local, arm_offsets(pose, (delta, -delta), .05))


def test_common_and_arm_movements_share_one_cap_and_preserve_arm_geometry():
    rng = torch.Generator().manual_seed(23)
    pose = torch.randn(128, 22, 3, generator=rng, dtype=torch.float64)
    left = torch.randn(128, 3, generator=rng, dtype=torch.float64) * .2
    right = torch.randn(128, 3, generator=rng, dtype=torch.float64) * .06
    right[:32] = 0
    common, local = split_correction(pose, left, right, .05)
    displacement = common[:, None] + local
    assert displacement.norm(dim=-1).max() <= .05 + 1e-12
    assert local[:, :18].count_nonzero() == 0
    updated = pose + displacement
    for parent, joint in ((16,18),(18,20),(16,20),(17,19),(19,21),(17,21)):
        torch.testing.assert_close((updated[:,joint]-updated[:,parent]).norm(dim=-1),
                                   (pose[:,joint]-pose[:,parent]).norm(dim=-1))
