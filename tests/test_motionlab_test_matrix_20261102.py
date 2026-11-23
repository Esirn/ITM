from run_publication_test_motionlab_20261102 import job_matrix


def test_full_populations_and_first_group_are_balanced_without_text_seed_duplicates():
    models=[dict(arm='motionlab_text',training_seed=None)]+[dict(arm='motionlab_imu',training_seed=s) for s in [20261012,20261013,20261014]]
    groups=[dict(candidates=list(range(i*32,(i+1)*32))) for i in range(16)]
    jobs=job_matrix(models,groups)
    assert len(jobs)==192 and len({j['id'] for j in jobs})==192
    assert len({j['population'] for j in jobs})==12
    for population in {j['population'] for j in jobs}:
        ids=[i for j in jobs if j['population']==population for i in j['indices']]
        assert len(ids)==len(set(ids))==512
    for stage in [1,2,3]:
        first=[j for j in jobs if j['stage']==stage][:4]
        assert len({j['population'] for j in first})==4 and all(j['indices']==groups[0]['candidates'] for j in first)
        assert sum(j['arm']=='motionlab_text' for j in jobs if j['stage']==stage)==16
