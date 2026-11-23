import json
from run_publication_direct_text_edits_20261102 import summarize

def test_partial_summary_handles_unfinished_seeds_without_nan():
    rows=[dict(arm='simple_text_imu',variant='clap',training_seed=20261012,
               motion_id=f'{i:06d}',metrics={'score':float(i),'distances':[1,2,3]}) for i in range(8)]
    value=summarize(rows)
    assert value['simple_text_imu']['clap']['metrics']['score']['mean']==3.5
    assert value['simple_text_imu']['clap']['metrics']['score']['training_seed_std'] is None
    assert value['simple_imu_only']=={}
    json.dumps(value,allow_nan=False)
