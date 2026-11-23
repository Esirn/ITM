import pytest
from run_publication_resources_20261103 import aggregate

def records():
    return [dict(repeat=i,wall_seconds=i+1,cuda_event_seconds=(i+1)/2,peak_allocated_bytes=100+i,
                 peak_reserved_bytes=200,incremental_peak_allocated_bytes=10+i) for i in range(5)]

def test_repeated_runtime_is_not_a_seed_interval_and_uses_all_five():
    row=aggregate(records())
    assert row['wall_seconds']['mean']==3 and row['wall_seconds']['median']==3
    assert row['wall_seconds']['minimum']==1 and row['wall_seconds']['maximum']==5
    assert row['peak_allocated_bytes']['maximum']==104
    with pytest.raises(AssertionError):aggregate(records()[:4])

def test_invalid_measurement_is_not_silently_dropped():
    rows=records();rows[3]['wall_seconds']=float('nan')
    with pytest.raises(AssertionError):aggregate(rows)
