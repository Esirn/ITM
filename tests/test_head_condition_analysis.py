import numpy as np
from analyze_head_condition_contribution import complete_metric_means, quality_proxy


def test_inherited_extra_columns_cannot_change_the_common_denominator():
    metrics, omitted = complete_metric_means([
        {"metrics":{"position":1.0,"historical_energy":4.0}},
        {"metrics":{"position":3.0}},
    ])
    assert metrics == {"position":2.0}
    assert omitted == ["historical_energy"]


def test_no_contact_has_missing_speed_and_explicit_zero_coverage():
    result = quality_proxy(np.ones((6,22,3)),np.zeros((6,4),dtype=bool))
    assert result["GT_contact_horizontal_speed_proxy_m_s"] is None
    assert result["GT_contact_stencils"] == result["GT_contact_coverage"] == 0
    assert result["floor_penetration_mean_proxy_m"] == 0
