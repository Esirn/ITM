from baseline_test_common_20261102 import summarize,source_effects


def test_draws_average_within_training_seed_and_deterministic_not_duplicated():
    rows=[]
    for seed,values in [(1,[1,3]),(2,[4,6]),(3,[7,9])]:
        for value in values:rows.append(dict(arm='generated',training_seed=seed,motion_id='a',metrics={'error':value,'unsupported':None}))
    rows.append(dict(arm='pose',training_seed=1,motion_id='a',metrics={'error':1,'unsupported':None}))
    a,b=summarize(rows)
    assert a['outputs']==6 and a['sources']==1 and a['metrics']['error']['mean']==5
    assert a['metrics']['error']['training_seed_std']==3
    assert b['outputs']==1 and b['metrics']['error']['training_seed_std'] is None
    assert b['metrics']['unsupported']['mean'] is None
    effects=source_effects(rows,[('generated','pose')],['error','unsupported'])
    assert effects['generated-minus-pose']['error']['mean_difference']==4
    assert 'unsupported' not in effects['generated-minus-pose']
