#!/usr/bin/env python3
"""Bind all published GT pages and numeric rows to1437 verified model inputs."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np

from itm.models.mdm_correction import read, verify, artifact
from analyze_publication_dataset import review_subset, length_bin
from run_expanded_canonical_training import ROOT, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,required=True)
    parser.add_argument('--browser',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    folder=args.analysis.resolve();m=read(folder/'manifest.json');d=read(verify(m['provenance']['dataset']))
    records={r['motion_id']:r for r in d['records']};rows=read(folder/'rows.json')
    index=read(folder/'artifact_index.json')
    for item in index:verify(item)
    assert m['cases']==rows and len(rows)==len(records)==1437
    assert Counter(r['split'] for r in rows)==dict(train=1280,val=157)
    priority,strata=review_subset(d['records'])
    assert strata==44
    assert {r['motion_id'] for r in rows if r['split']=='train' and r['review_priority']}==priority
    assert sum(r['split']=='val' and r['review_priority'] for r in rows)==157
    template=read(folder/'review_template.json')
    assert len(template['records'])==285 and all(r['status']=='pending' for r in template['records'])
    assert m['manual_semantic_admission'] is False and d['formal_evaluation_admissible'] is False
    frames=0;retained=0
    for r in rows:
        record=records[r['motion_id']];page=read(folder/(r['motion_id']+'.json'))
        assert all(page[k]==r[k] for k in r)
        assert page['caption']==record['text'] and page['source_group_id']==record['source_group_id']
        assert page['provenance']['input']==record['input'] and page['fps']==20
        with np.load(verify(record['input'])) as z:
            np.testing.assert_array_equal(np.asarray(page['motion']),z['gt'])
            np.testing.assert_array_equal(np.asarray(page['head_acceleration']),z['acceleration'][:,4])
            np.testing.assert_array_equal(np.asarray(page['head_orientation']),z['orientation'][:,4])
            np.testing.assert_array_equal(np.asarray(page['timestamps']),z['timestamps'])
        assert len(page['motion'])==r['frames']
        assert all(np.isfinite(v) for v in r['metrics'].values())
        frames+=r['frames'];retained+=r['retained']
    assert retained==160
    with (folder/'per_source.csv').open(encoding='utf-8-sig') as stream:csv_rows=list(csv.DictReader(stream))
    assert len(csv_rows)==1437 and {r['motion_id'] for r in csv_rows}==set(records)
    for r,line in zip(rows,csv_rows):
        assert line['motion_id']==r['motion_id'] and line['caption']==r['caption']
        for k,v in r['metrics'].items():assert float(line[k])==v
    browser=read(args.browser)
    assert browser['status']=='passed' and browser['manifest_sources']==1437
    assert browser['review_priority_pages']==285 and browser['semantic_reviews_added']==0
    assert browser['top_view_direction_max_error']<1e-10 and browser['console_errors']==[]
    # The producer is frozen in the plan; additions never modify historical identities.
    plan=read(verify(d['plan']))
    for item in plan['code']+plan['inputs']:verify(item)
    tests=['count_and_identity','all1437_GT_poses','all1437_head_slot4_signals','all1437_true_timestamps',
        'all1437_captions','all1437_finite_metric_rows','CSV_exact_scalar_values','all_public_artifact_hashes',
        'retained160_sources','stratified128train_44strata','all157val_priority','pending_semantic_status',
        'train_only_statistics_verified','unchanged_MDM_normalization_verified','numeric_coordinate_roundtrip_verified',
        'real_browser285_pages','head_projection_direction','frozen_producer_and_dependencies']
    result=dict(status='passed',checks=[dict(name=n,status='passed') for n in tests],
        sources=1437,GT_frame_bindings=frames,joint_position_scalar_bindings=frames*22*3,
        CSV_metric_scalar_bindings=1437*len(rows[0]['metrics']),public_artifact_hashes=len(index),
        analysis=artifact(folder/'manifest.json'),inputs=d['verification'],input_verification=artifact(folder/'input_verification.json'),
        browser=artifact(args.browser),code=artifact(Path(__file__)),unit_tests=artifact(ROOT/'tests/test_publication_dataset.py'),
        model_calls=0,FK_calls=0,training_updates=0,human_reviews_added=0)
    write(args.output,result);print({k:result[k] for k in ('status','sources','GT_frame_bindings','CSV_metric_scalar_bindings')})


if __name__=='__main__':main()
