import pytest
import torch

from run_head_condition_contribution import condition_flags


def inputs():
    return dict(text_condition_present=torch.ones(1, dtype=torch.bool),
                imu_condition_present=torch.ones(1, dtype=torch.bool),
                text_embed=torch.ones(1, 1, 4),
                imu=torch.ones(1, 7, 6, 12),
                imu_frame_mask=torch.ones(1, 7, dtype=torch.bool),
                sensor_mask=torch.tensor([[False, False, False, False, True, False]]),
                imu_timestamps=torch.arange(7)[None] / 20)


def test_IMU_missing_preserves_text_and_exercises_gate():
    original = inputs()
    result = condition_flags(original, "imu_off")
    assert result["text_condition_present"].all() and not result["imu_condition_present"].any()
    assert torch.equal(result["text_embed"], original["text_embed"])
    assert not result["backbone_bypass"].any()
    assert original["imu_condition_present"].all()


def test_text_missing_preserves_IMU_and_real_time():
    original = inputs()
    result = condition_flags(original, "text_off")
    assert not result["text_condition_present"].any() and result["imu_condition_present"].all()
    assert not result["text_embed"].any()
    for key in ("imu", "imu_frame_mask", "sensor_mask", "imu_timestamps"):
        assert torch.equal(result[key], original[key])
    assert original["text_embed"].all()


def test_unknown_intervention_fails_closed():
    with pytest.raises(ValueError):
        condition_flags(inputs(), "paired")
