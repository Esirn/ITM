"""Replay the same terminal correction through HumanML position and rotation decoders."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from data_loaders.humanml.scripts import motion_process as hml
import replicate_forearm_guidance_dose_20261130 as rest
import run_forearm_guidance_dose_20261130 as dose
from run_arm_text_probe_20261201 import artifact,compact,factorial,prior,read,verify

OUT=dose.OUT.parent/'forearm-fk-20261203-v2'
BONES=Path('/home/a200/0proj/datasets/all/new_joints/000021.npy')


def run():
    pub,base,_,mean,std,_,cal=prior.assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    archives=[(r,read(r/'plan.json')) for r in (dose.OUT,rest.OUT)]
    ids=[mid for _,p in archives for mid in p['ids']]
    assert len(ids)==len({tasks[i]['source_group_id'] for i in ids})==157
    assert archives[0][1]['job']==archives[1][1]['job']
    plan=dict(ids=ids,review_ids=ids,archives=[artifact(r/'plan.json') for r,_ in archives],
              job=archives[0][1]['job'],bone_template=artifact(BONES),decoder=artifact(Path(hml.__file__)),
              corrector=artifact(Path(factorial.correct.__code__.co_filename)),calibration=base['calibration'],
              primary='Corrected minus raw mean left/right installation-point RMSE within each decoder; paired bootstrap by source.',
              runner=artifact(Path(__file__)))
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:raise ValueError('Plan differs')
    compact(OUT/'plan.json',plan)
    skel=hml.Skeleton(torch.from_numpy(hml.t2m_raw_offsets),hml.t2m_kinematic_chain,'cpu')
    skel.get_offsets_joints(torch.from_numpy(np.load(BONES)[0]).float())
    def decode(f):
        x=torch.from_numpy(f*std+mean)
        return dict(pos=hml.recover_from_ric(x,22).numpy(),fk=hml.recover_from_rot(x,22,skel).numpy())
    values=[];gt_checks=[];fk_change=[];relative_change=[];pos_relative=[];start=monotonic()
    for directory,p in archives:
        for mid in p['ids']:
            task=tasks[mid]; item=prior.read_item(task)
            record=read(directory/'records'/(mid+'.json'));assert record['input']==task['input']
            with np.load(verify(record['features'])) as z:raw=z['half']
            with np.load(verify(task['input'])) as z:gt=decode(z['motion'])
            np.testing.assert_allclose(gt['pos'],item['gt'],atol=2e-4,rtol=1e-5)
            gt_checks.append(float(np.linalg.norm(gt['fk']-gt['pos'],axis=-1).mean()*100))
            fb=factorial.study.timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
            corrected=factorial.correct(raw,fb)
            np.testing.assert_array_equal(raw[:,0],corrected[:,0])
            np.testing.assert_array_equal(raw[:,67:193],corrected[:,67:193])
            scores={};motions={}
            for view,feat in [('raw',raw),('feedback',corrected)]:
                for decoder,motion in decode(feat).items():
                    met,_=prior.measurement(motion,item,cal)
                    if decoder=='pos':
                        for k in ['left_rmse','right_rmse']:
                            np.testing.assert_allclose(met[k],record['metrics'][view]['half'][k],rtol=2e-5,atol=2e-4)
                    tag=decoder+'_'+view
                    scores[tag]=dict(rmse=(met['left_rmse']+met['right_rmse'])/2,jerk=met['jerk'])
                    motions[tag]=motion
            fk_change.append(float(abs(motions['fk_raw']-motions['fk_feedback']).max()))
            for decoder,store in [('fk',relative_change),('pos',pos_relative)]:
                before=motions[decoder+'_raw'];after=motions[decoder+'_feedback']
                diff=(after-after[:,:1])-(before-before[:,:1])
                store.append(float(np.linalg.norm(diff[:,[18,19,20,21]],axis=-1).mean()*100))
            assert np.isfinite(list(v['rmse'] for v in scores.values())).all()
            compact(OUT/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],metrics=scores,
                gt=item['gt'].round(4).tolist(),motions={k:a.round(4).tolist() for k,a in motions.items()}))
            values.append(scores);n=len(values)
            compact(OUT/'progress.json',dict(done=n,total=len(ids),eta_seconds=round((monotonic()-start)*(len(ids)-n)/n)))
    means={t:{k:float(np.mean([r[t][k] for r in values])) for k in a} for t,a in values[0].items()}
    effects={d:factorial.interval([r[d+'_feedback']['rmse']-r[d+'_raw']['rmse'] for r in values]) for d in ('pos','fk')}
    compact(OUT/'summary.json',dict(n=len(ids),means=means,delta_rmse=effects,gt_decoder_mpjpe_cm=float(np.mean(gt_checks)),
                                    max_fk_change_m=max(fk_change),fk_arm_local_change_cm=float(np.mean(relative_change)),pos_arm_local_change_cm=float(np.mean(pos_relative)),plan=artifact(OUT/'plan.json')))


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():run()
