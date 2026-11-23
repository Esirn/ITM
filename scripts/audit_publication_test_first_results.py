#!/usr/bin/env python3
"""Replay the fixed first-group presentation without any inference or selection."""
import numpy as np
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write
from run_publication_test_main import load_item,result
from publication_robustness import motion_metrics


def main():
    planpath=ROOT/'docs/itm_rework/protocol/publication_test_main_20261021_v1/plan.json'
    p=read(planpath);out=ROOT/'outputs/itm_rework/analysis/publication-test-main-first-results-20261021-v1'
    data=read(out/'results.json');dataset=read(verify(p['dataset']))
    mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    examples={r['motion_id']:r for r in p['examples']};ids=[p['examples'][i]['motion_id'] for i in p['jobs'][0]['indices']]
    assert ids==data['source_ids'] and len(data['per_source'])==128
    gt_reference={r['motion_id']:r for r in read(ROOT/'docs/itm_rework/protocol/publication_test_main_20261021_v1/GT_semantic_audit.json')['rows']}
    full_rows={};noise={};clip={}
    for a in data['rows_archives']:
        passed=result(verify(a))
        for row in passed['rows']:
            mid=row['motion_id'];full_rows[passed['arm'],mid]=row
            if mid in noise:assert noise[mid]==row['random_plans'][0]['random_plan_id'] and clip[mid]==row['text_embedding_sha256']
            noise[mid]=row['random_plans'][0]['random_plan_id'];clip[mid]=row['text_embedding_sha256']
    cells=0
    for row in data['per_source']:
        mid,arm=row['motion_id'],row['arm'];assert row['caption']==examples[mid]['caption']
        if arm=='GT':
            item=load_item(examples[mid]);expected=motion_metrics(item['gt'],item,mean,std)
            expected.update(matching_score=gt_reference[mid]['matching_score'],R_precision_top1_32candidate=float(gt_reference[mid]['rank']==1))
        else:expected=full_rows[arm,mid]['metrics']
        assert set(row['metrics'])==set(expected)
        for key,value in expected.items():
            if value is None:assert row['metrics'][key] is None
            else:np.testing.assert_allclose(row['metrics'][key],value,rtol=0,atol=1e-12);cells+=1
    for summary in data['summary']:
        selected=[r for r in data['per_source'] if r['arm']==summary['arm']]
        assert len(selected)==summary['sources']==32
        for key,value in summary['metrics'].items():np.testing.assert_allclose(value,np.mean([r['metrics'][key] for r in selected]),rtol=0,atol=1e-12)
    write(out/'audit.json',dict(status='passed',metric_cells=cells,sources=32,rows=128,
        paired_noise_groups=len(noise),CLIP_hashes_equal=True,source_selection_unchanged=True,
        plan=artifact(planpath),results=artifact(out/'results.json'),auditor=artifact(__import__('pathlib').Path(__file__)),model_calls=0,formal_test_admitted=False))
    print(dict(status='passed',metric_cells=cells,sources=32,paired_noise_groups=len(noise)),flush=True)


if __name__=='__main__':main()
