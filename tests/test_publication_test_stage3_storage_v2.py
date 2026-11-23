"""Validate the remaining-job boundary and the two-draw FID aggregation unit."""
import json
from pathlib import Path
import numpy as np
from recover_publication_test_stage3_storage_20261022_v2 import partition
from analyze_publication_test_stage3_full_20261022 import summarize_populations


def test_storage_resume_and_full_report_cover_exact_frozen_jobs():
    root=Path(__file__).resolve().parents[1]
    plan=json.loads((root/'docs/itm_rework/protocol/publication_test_main_20261021_v1/plan.json').read_text())
    stage=[j for j in plan['jobs'] if j['stage']==3]
    pending=partition(stage,[j['id'] for j in stage[:89]])
    assert len(pending)==23 and 32*len(pending)==736
    assert pending[0]['id']=='controlnet-20261013-20261113--group12'
    jobs=[j for j in plan['jobs'] if j['stage']<=3]
    assert len(jobs)==224 and len({j['population'] for j in jobs})==14
    for population in {j['population'] for j in jobs}:
        indices=[i for j in jobs if j['population']==population for i in j['indices']]
        assert len(indices)==len(set(indices))==512 and set(indices)==set(range(512))


def test_population_metrics_average_draws_before_training_seed_sd():
    rows=[]
    for arm in ['absolute','controlnet']:
        for seed,values in zip([20261012,20261013,20261014],[(1.,3.),(4.,6.),(7.,9.)]):
            for sample,value in zip([20261112,20261113],values):
                rows.append(dict(arm=arm,training_seed=seed,sampling_seed=sample,FID_512=value,Diversity_300=value*2))
    rows += [dict(arm='MDM',training_seed=None,sampling_seed=s,FID_512=v,Diversity_300=v*2)
             for s,v in [(20261112,2.),(20261113,4.)]]
    summary=summarize_populations(rows)
    np.testing.assert_allclose(summary['absolute']['FID_512']['mean'],5.)
    np.testing.assert_allclose(summary['absolute']['FID_512']['training_seed_std'],3.)
    assert summary['MDM']['FID_512']==dict(mean=3.,training_seed_std=None)
