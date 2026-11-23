#!/usr/bin/env python3
"""Add the downloadable common per-source CSV without changing frozen results."""
import argparse
import csv
from pathlib import Path
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write


def export(plan_path,run):
    plan=read(plan_path);public=Path(plan['analysis_directory']);destination=public/'per_source.csv'
    if destination.exists():raise FileExistsError(destination)
    assert read(public/'completion_delivery.json')['status']=='passed'
    reference=ROOT/'outputs/itm_rework/analysis/publication-controlnet-full-20261016-v1/per_source.csv'
    with reference.open() as stream:reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
    assert len(rows)==3297
    for seed in plan['seeds']:
        for arm in ('simple_text_imu','simple_imu_only'):
            result=read(run/str(seed['seed'])/'artifacts'/(arm+'-pass.json'))
            assert result['deterministic'] and result['sampling_seed']==0
            for r in result['rows']:
                row=dict(arm=arm,training_seed=seed['seed'],sampling_seed=0,motion_id=r['motion_id'],**r['metrics'])
                assert set(row)==set(fields)
                rows.append(row)
    assert len(rows)==3297+157*2*len(plan['seeds'])
    with destination.open('x',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    write(public/'csv_delivery.json',dict(status='passed',csv=artifact(destination),rows=len(rows),reused_rows=3297,
        direct_rows=157*2*len(plan['seeds']),deterministic_predictions_duplicated=False,
        reference_csv=artifact(reference),plan=artifact(plan_path),code=artifact(Path(__file__))))
    print(dict(rows=len(rows),csv=str(destination)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();export(a.plan.resolve(),a.run.resolve())
