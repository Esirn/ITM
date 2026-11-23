#!/usr/bin/env python3
"""Bind the26 additional completed jobs after an unchanged storage-budget stop."""
import shutil
from pathlib import Path
import run_publication_test_main as original
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write

OUT=ROOT/'outputs/itm_rework/protocol/publication_test_stage3_storage_stop_20261022_v1'


def main():
    assert not (OUT/'audit.json').exists()
    plan=read(original.PROTOCOL/'plan.json')
    run=ROOT/'outputs/itm_rework/method/publication_test_stage3_recovery_authorized_20261022_v1'
    q=read(run/'queue_status.json')
    assert q['status']=='failed' and q['failure']['type']=='OSError' and 'Storage budget' in q['failure']['message']
    recovery_path=ROOT/'docs/itm_rework/protocol/publication_test_stage3_recovery_20261022_v1/plan.json'
    recovery=read(recovery_path);done=q['completed_jobs'];jobs=[j for j in plan['jobs'] if j['stage']==3]
    assert len(done)==89 and done==[j['id'] for j in jobs[:89]] and done[:63]==recovery['inherited_completed_jobs']
    checked=original.audit(plan,jobs[63:89]);assert checked['samples']==832 and checked['scalar_replays']==25792
    for job in jobs[63:89]:
        assert read(run/job['id']/'worker_status.json')['status']=='completed'
        for row in read(original.ANALYSIS/'rows'/(job['id']+'.json'))['rows']:verify(row['source'])
    assert read(verify(recovery['interruption_audit']))['scalar_replays']==62496
    OUT.mkdir(parents=True,exist_ok=True)
    for src,name in [(run/'queue_status.json','recovery_queue_snapshot.json'),
                     (original.RUN/'stage3/queue_status.json','canonical_queue_snapshot.json')]:
        dst=OUT/name
        if dst.exists():assert artifact(src)['sha256']==artifact(dst)['sha256']
        else:shutil.copyfile(src,dst)
    checked.update(plan=artifact(original.PROTOCOL/'plan.json'),recovery_plan=artifact(recovery_path),
        previous_stage3_audit=recovery['interruption_audit'],recovery_queue=artifact(OUT/'recovery_queue_snapshot.json'),
        canonical_queue=artifact(OUT/'canonical_queue_snapshot.json'),completed_jobs=89,completed_stage3_outputs=2848,
        cumulative_stage3_scalar_replays=88288,complete_source_groups=list(range(12)),remaining_jobs=23,remaining_outputs=736,
        minimum_free_bytes=plan['budget']['minimum_free_bytes']+23*plan['budget']['per_job_output_bound_bytes']+plan['budget']['delivery_reserve_bytes'],
        free_bytes=shutil.disk_usage(ROOT).free,generator=artifact(Path(__file__)),model_calls=0,training_updates=0)
    write(OUT/'audit.json',checked)
    print(dict(status='passed',new_verified_outputs=832,new_scalar_replays=25792,stage3_verified=2848,
               remaining=736,cumulative_stage3_scalar_replays=88288),flush=True)


if __name__=='__main__':main()
