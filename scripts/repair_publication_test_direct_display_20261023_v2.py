#!/usr/bin/env python3
"""CPU-only display delivery repair. Keep failed v1 and all numerical/model outputs unchanged."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from itm.models.mdm_correction import ROOT, artifact, read, verify
from run_expanded_canonical_training import write

OLD=ROOT/'outputs/itm_rework/analysis/publication-test-direct-20261023-v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-test-direct-results-20261023-v2'
PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_test_direct_display_repair_20261023_v2'
DELIVERY=ROOT/'outputs/itm_rework/protocol/publication_test_direct_display_repair_20261023_v2'
RUN=ROOT/'outputs/itm_rework/method/publication_test_direct_authorized_20261023_v1'


def prepare():
    assert not any(p.exists() for p in [OUT,PROTOCOL,DELIVERY])
    scientific=ROOT/'docs/itm_rework/protocol/publication_test_direct_20261023_v1/plan.json'
    plan=read(scientific)
    assert read(RUN/'queue_status.json')['status']=='failed'
    assert read(RUN/'worker_status.json')['status']=='completed'
    numeric=ROOT/'outputs/itm_rework/protocol/publication_test_direct_20261023_v1/numeric_delivery.json'
    n=read(numeric);assert n['status']=='passed' and n['predictions']==3072
    assert n['motion_quality_scalar_replays']==95232
    assert read(OLD/'report_audit.json')['status']=='passed'
    for a in plan['expected_artifacts']:verify(a)
    predictions=0
    for ref in n['passes']:
        passed=read(verify(ref));verify(passed['embeddings'])
        for r in passed['rows']:
            verify(r['source']);predictions+=1
    assert predictions==3072
    deps=[artifact(p) for p in [
        Path(__file__),scientific,numeric,OLD/'report_audit.json',OLD/'results.json',OLD/'index.html',
        RUN/'queue_status.json',RUN/'worker_status.json',
        ROOT/'outputs/itm_rework/protocol/publication_test_direct_results_20261023_v1-browser/failure.json',
        ROOT/'outputs/itm_rework/protocol/publication_test_direct_20261023_v1/browser/failure.json',
        ROOT/'outputs/itm_rework/protocol/publication_test_direct_20261023_v1/controlled_browser_stop.json',
        ROOT/'src/itm/demo/static/test-direct-v2-review.html',ROOT/'src/itm/demo/static/test-direct-v2-review.js',
        ROOT/'scripts/check_publication_test_direct_v2_20261023.cjs',
        ROOT/'scripts/check_publication_test_direct_results_v2_20261023.cjs']]
    for p in [OUT,PROTOCOL,DELIVERY]:p.mkdir(parents=True)
    os.link(OLD/'results.json',OUT/'results.json')
    page=(OLD/'index.html').read_text()
    assert '/static/test-direct-review.html' in page
    (OUT/'index.html').write_text(page.replace('/static/test-direct-review.html','/static/test-direct-v2-review.html'))
    live=read(OLD/'live.json');live.pop('failure',None)
    live.update(status='checking',progress=read(RUN/'worker_status.json'))
    write(OUT/'live.json',live)
    write(PROTOCOL/'plan.json',dict(version='publication-test-direct-display-repair-20261023-v2',
        scientific_plan=artifact(scientific),numeric=artifact(numeric),dependencies=deps,
        correction='Generative progress job.id is optional; deterministic progress uses active_model. Fresh v2 page reads unchanged v1 predictions; no numerical/model change.',
        original_failure_preserved=True,verified_existing_predictions=predictions,
        results=artifact(OUT/'results.json'),page=artifact(OUT/'index.html'),
        budget=dict(absolute_seconds=2400,per_check_seconds=1200,first_failure_stop=True,
                    automatic_failure_retry=False,model_calls=0,training_updates=0),formal_test_admitted=False))
    print(json.dumps(dict(status='prepared',verified_predictions=3072,model_calls=0)),flush=True)


def execute():
    plan=read(PROTOCOL/'plan.json')
    assert not (DELIVERY/'queue_status.json').exists()
    for a in plan['dependencies']+[plan['results'],plan['page']]:verify(a)
    started=time.monotonic();completed=[]
    def publish(status,**extra):write(DELIVERY/'queue_status.json',dict(status=status,completed=completed,elapsed_seconds=time.monotonic()-started,**extra))
    publish('running')
    checks=[('motions','check_publication_test_direct_v2_20261023.cjs',['--stage','4']),
            ('results','check_publication_test_direct_results_v2_20261023.cjs',[])]
    try:
        for name,script,options in checks:
            remain=plan['budget']['absolute_seconds']-(time.monotonic()-started);assert remain>0
            command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts'/script),str(DELIVERY/name)]+options
            with (DELIVERY/(name+'.log')).open('x') as log:
                subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,
                               timeout=min(remain,plan['budget']['per_check_seconds']))
            receipt=read(DELIVERY/name/'browser_check.json');assert receipt['status']=='passed'
            completed.append(dict(name=name,browser=artifact(DELIVERY/name/'browser_check.json')));publish('running')
        live=read(OUT/'live.json');live.update(status='completed',progress=None);write(OUT/'live.json',live)
        write(OUT/'completion_delivery.json',dict(status='passed',display_repair_plan=artifact(PROTOCOL/'plan.json'),
            inherited_numeric=plan['numeric'],inherited_report=artifact(OLD/'report_audit.json'),
            results=artifact(OUT/'results.json'),page=artifact(OUT/'index.html'),
            browsers=completed,model_calls=0,training_updates=0,formal_test_admitted=False))
        publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure)
        live=read(OUT/'live.json');live.update(status='failed',failure=failure);write(OUT/'live.json',live);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','execute']);args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:execute()
