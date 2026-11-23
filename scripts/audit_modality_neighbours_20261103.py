#!/usr/bin/env python3
"""Fingerprint inspected public sources and verify narrowly scoped static findings."""
import ast,json
from pathlib import Path
from itm.models.mdm_correction import ROOT,read,artifact,verify
from run_expanded_canonical_training import write


def main():
    out=ROOT/'outputs/itm_rework/protocol/modality_stage1_literature_20261103_v1'
    assert not (out/'audit.json').exists()
    ego=Path('/home/a200/0relatedworks/ego4o-code-release')
    rel='EgoOmniMocap/mmpose/models/ego_omni_mocap/imuposer_encoder.py';source=(ego/rel).read_text();tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='IMUPoserEncoder')
    ik=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='ik_fit')
    assignments=[n for n in ast.walk(ik) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='acc_loss' for t in n.targets)]
    augments=[n for n in ast.walk(ik) if isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Name) and n.target.id=='acc_loss']
    assert len(assignments)==1 and isinstance(assignments[0].value,ast.Constant) and assignments[0].value.value==0 and not augments
    fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_limb_orientation_from_imu')
    masked=[n for n in ast.walk(fun) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant) and n.value.value is False and any('sensor_available[:, :, 1]'==ast.unparse(t) for t in n.targets)]
    assert len(masked)==1
    cfg=ego/'EgoOmniMocap/configs/rebuttal/test_imuposer_speed.py';assert 'acc_weight=1' in cfg.read_text() and 'with_post_optimization=True' in cfg.read_text()
    # These are source observations, not a checkpoint run or a claim about every Ego4o class.
    static_findings=dict(ego4o=dict(local_commit='f24fbafe8347647e2803be322b1a4ce93077d86f',class_name='IMUPoserEncoder',
        active_acceleration_loss_assignments=[n.lineno for n in assignments],active_acceleration_loss_updates=0,
        head_excluded_from_post_optimization_line=masked[0].lineno,head_input_still_encoded=True,
        scope='Only inspected IMUPoserEncoder post-optimization path; no claim about all paper variants or learned head conditioning'),
        cmc=dict(official_repository='https://github.com/CDLCHOI/cmc_release',official_label='TMM2026 as stated by authors in README',
        trajectory_source='Same-motion global joints from recover_from_ric then random_mask_train',
        stages='Stage1 predicted67D positions -> stage2 masked inpainting; masked constraints retained during and after sampling',
        condition_conflict='Inspected paired data and joint-constraint sampler; architectural/optimization interference is not itself a benchmark of mutually impossible text/IMU input',
        scope='Nine small public source files inspected; no weights or model execution; not an exhaustive absence claim'))
    cmc=[]
    for p in sorted(out.glob('cmc-*')):
        original=p.name[len('cmc-'):].replace('__','/')
        cmc.append(dict(source_url='https://raw.githubusercontent.com/CDLCHOI/cmc_release/master/'+original,artifact=artifact(p)))
    assert len(cmc)==9
    omni=read(ROOT/'outputs/itm_rework/protocol/omnicontrol_implementation_audit_20261103_v1/audit.json')
    for a in omni['files']:verify(a)
    write(out/'audit.json',dict(status='passed_read_only_static_audit',findings=static_findings,CMC_sources=cmc,
        Ego4o_sources=[artifact(ego/rel),artifact(cfg)],OmniControl_audit=artifact(ROOT/'outputs/itm_rework/protocol/omnicontrol_implementation_audit_20261103_v1/audit.json'),
        API_fallback_record=artifact(out/'api_failure.json'),external_models_executed=False,new_training=0))
    print(json.dumps(dict(status='passed',CMC_files=len(cmc),Ego4o_static_checks=3,OmniControl_files=7)))


if __name__=='__main__':main()
