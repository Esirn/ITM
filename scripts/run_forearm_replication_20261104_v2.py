#!/usr/bin/env python3
"""Fill the two missing forearm-training seeds, without changing the method."""
import argparse,fcntl,json,os,signal,subprocess,sys,time,shutil
from pathlib import Path
from datetime import datetime,timezone
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts,summarize,source_effects
import numpy as np

PROTOCOL=ROOT/'docs/itm_rework/protocol/forearm_replication_20261104_v2'
RUN=ROOT/'outputs/itm_rework/method/forearm_replication_authorized_20261104_v2'
OUT=ROOT/'outputs/itm_rework/analysis/forearm-replication-20261104-v2'
BASE=ROOT/'docs/itm_rework/protocol/transpose_sites_experiments_20261104_v2'
MASTER=ROOT/'outputs/itm_rework/analysis/transpose-sites-paper-edit-20261104-v3'
SEEDS=(20261013,20261014);CONFIG='head_forearms'


def bind(seed):
    import run_transpose_sites_experiments_20261104_v2 as impl
    impl.PROTOCOL,impl.RUN,impl.OUT,impl.SEED=PROTOCOL/str(seed),RUN/str(seed),OUT/str(seed),seed
    return impl


def prepare():
    assert not any(p.exists() for p in [PROTOCOL,RUN,OUT])
    assert read(MASTER/'completion_delivery.json')['status']=='completed'
    base=read(BASE/'plan.json');training=read(ROOT/'docs/itm_rework/protocol/publication_controlnet_formal_20261015_v1/plan.json')
    ds=read(verify(base['dataset']));deps=base['expected_artifacts']+[artifact(p) for p in [Path(__file__),BASE/'plan.json',MASTER/'completion_delivery.json',
        ROOT/'scripts/run_transpose_sites_experiments_20261104_v2.py',ROOT/'src/itm/demo/static/forearm-replication-20261104-v2.html',
        ROOT/'src/itm/demo/static/forearm-replication-case-20261104-v2.html',ROOT/'src/itm/demo/static/forearm-replication-case-20261104-v2.js',ROOT/'scripts/check_forearm_replication_20261104_v2.cjs']]
    for seed in SEEDS:
        seedentry=next(s for s in training['seeds'] if s['seed']==seed);deps += [seedentry['initial'],seedentry['schedule']]
        path=ROOT/f'outputs/itm_rework/method/publication_controlnet_full_authorized_20261016_v1/controlnet-{seed}-20261112/artifacts/pass.json';p=read(path)
        deps += [artifact(path),p['embeddings']]+[r['source'] for r in p['rows']]
    deps=unique_artifacts(deps)
    assert not any('/paper/' in a['path'] for a in deps)
    for a in deps:verify(a)
    exposures={}
    for seed in SEEDS:
        entry=next(s for s in training['seeds'] if s['seed']==seed);rows=[json.loads(line) for line in verify(entry['schedule']).read_text().splitlines()]
        assert len(rows)==128000
        present=sum(r['imu_present'] for r in rows)
        exposures[str(seed)]=dict(optimizer_updates=8000,nominal_sequences=128000,IMU_present_sequences=present,text_present_sequences=sum(r['text_present'] for r in rows),active_exposures_per_slot={str(i):present for i in [0,1,4]})
    PROTOCOL.mkdir(parents=True);OUT.mkdir(parents=True)
    plan=dict(version='forearm-replication-20261104-v2',training_seeds=list(SEEDS),reused_seed=20261012,sampling_seed=20261112,config=CONFIG,
        dataset=base['dataset'],predecessor_failure=artifact(ROOT/'outputs/itm_rework/method/forearm_replication_authorized_20261104_v1/queue_status.json'),expected_artifacts=deps,preferred_gpu_uuid=base['preferred_gpu_uuid'],exposures=exposures,
        protected_material={p:h for p,h in base['protected_hashes'].items() if not p.startswith('paper/')},
        budget=dict(absolute_seconds=21600,training_updates=16000,new_full_predictions=314,new_training_previews=80,parity_samples=4,
            per_training_worker_seconds=7200,per_sampling_worker_seconds=2700,memory_bytes=8*1024**3,minimum_free_bytes=15*1024**3,maximum_output_bytes=10*1024**3,first_failure_stop=True,automatic_failure_retry=False),
        notes=['Replication of existing head+bilateralforearm ControlNet adaptation; not evidence for new measurement-feedback/text-projection modules.',
            'Same1280train/157val, original per-seed initialization and stochastic schedule,8000updates, frozenMDM/CLIP, absolute encoding, same optimizer/loss; no continuation from seed20261012 weights.',
            'Reuse head-only weights for each corresponding seed. One addressed sampling draw per model, not the complete3draw protocol.',
            'Main aggregate includes only training seeds with complete paired head/forearm157 results; never average an unmatched head seed into the contrast.',
            'Paper files remain editable under the current user instruction. Preserve paper snapshots, but scientific compute gates do not assert paper hashes. Data/code/weights and historical/user records stay frozen.'])
    write(PROTOCOL/'plan.json',plan)
    snapshots=PROTOCOL/'paper_at_prepare';snapshots.mkdir()
    for name in ['0_abstract.tex','1_introduction.tex','references.bib']:shutil.copyfile(ROOT/'paper/latex-ITM/sec-cn'/name,snapshots/name)
    for seed in SEEDS:
        public=OUT/str(seed);public.mkdir();seedentry=next(s for s in training['seeds'] if s['seed']==seed)
        refpath=ROOT/f'outputs/itm_rework/method/publication_controlnet_full_authorized_20261016_v1/controlnet-{seed}-20261112/artifacts/pass.json';ref=read(refpath)
        references=dict(base['references']);references['head']=dict(pass_artifact=artifact(refpath),embeddings=ref['embeddings'],rows=[{k:r[k] for k in ['motion_id','source','metrics','checkpoint']} for r in ref['rows']])
        seedplan=dict(base,version='forearm-replication-seed-v1',training_seed=seed,new_configs=[CONFIG],references=references,expected_artifacts=deps,notes=plan['notes'])
        write(PROTOCOL/str(seed)/'plan.json',seedplan)
        pp=read(BASE/'formal'/(CONFIG+'.json'));pp.update(seeds=[seedentry],parent_plan=artifact(PROTOCOL/'plan.json'),expected_artifacts=deps,analysis_directory=str(public/'training/formal'/CONFIG))
        write(PROTOCOL/str(seed)/'formal'/(CONFIG+'.json'),pp)
        write(public/'training/formal'/CONFIG/'live.json',dict(status='prepared',stage='formal',sensor_config=CONFIG,slots=base['configs'][CONFIG],points=[],progress=None,previews=pp['previews'],notes=plan['notes']))
        for folder in ['inputs']:
            for source in sorted((MASTER/folder).glob('*.json')):
                target=public/folder/source.name;target.parent.mkdir(parents=True,exist_ok=True);os.link(source,target)
        for name in ['data_audit.json','data_status.json']:os.link(MASTER/name,public/name)
        write(public/'live.json',dict(status='prepared',phase='prepared',plan=artifact(PROTOCOL/str(seed)/'plan.json'),configs=base['configs'],examples=base['examples'],completed_probes=[],completed_formal=[],completed_full=[],summary=[],progress=None,notes=plan['notes']))
    write(OUT/'live.json',dict(status='prepared',phase='prepared',completed_seeds=[],active_seed=None,summary=[],notes=plan['notes'],training_seeds=list(SEEDS),reused_seed=20261012))
    aggregate();print(json.dumps(dict(status='prepared',new_training_seeds=list(SEEDS),updates=16000,new_full_predictions=314)),flush=True)


def aggregate():
    live=read(OUT/'live.json');paths=[MASTER]+[OUT/str(s) for s in live['completed_seeds']];passes=[]
    for path in paths:
        for arm in ['head',CONFIG]:passes.append(read(path/'passes'/(arm+'.json')))
    passes.append(read(MASTER/'passes/MDM.json'));rows=[r for p in passes for r in p['rows']];summary=summarize(rows)
    for g in summary:
        pp=[p for p in passes if p['arm']==g['arm']];g['FID_fullbody']=float(np.mean([p['FID_fullbody'] for p in pp]));g['FID_seed_std']=float(np.std([p['FID_fullbody'] for p in pp],ddof=1)) if len(pp)>1 else None;g['complete_seed_models']=len(pp)
    live['summary']=summary;write(OUT/'live.json',live)
    compact(OUT/'results.json',dict(status=live['status'],paired_complete_seeds=[20261012]+live['completed_seeds'],sampling_draws_per_model=1,summary=summary,effects=source_effects(rows,[(CONFIG,'head')],['head_acceleration_RMSE_m_s2','left_forearm_acceleration_RMSE_m_s2','right_forearm_acceleration_RMSE_m_s2','matching_score','jerk_absolute_m_s3']),notes=read(PROTOCOL/'plan.json')['notes']))


def execute():
    assert not RUN.exists();RUN.mkdir(parents=True);plan=read(PROTOCOL/'plan.json');started=time.monotonic();deadline=started+plan['budget']['absolute_seconds']
    import torch
    torch.set_num_threads(2)
    from itm_contended_gpu_preflight import preflight_gpu
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    script=str(Path(__file__).resolve());node='/home/a200/miniconda3/bin/node';checker=str(ROOT/'scripts/check_forearm_replication_20261104_v2.cjs')
    def status(phase,seed):
        live=read(OUT/'live.json');live.update(status='running',phase=phase,active_seed=seed);write(OUT/'live.json',live);write(RUN/'queue_status.json',dict(status='running',phase=phase,training_seed=seed,elapsed_seconds=time.monotonic()-started))
    def protect():
        for p,h in plan['protected_material'].items():assert artifact(ROOT/p)['sha256']==h,p
    def command(name,args,limit,callback=None):
        if shutil.disk_usage(ROOT).free<plan['budget']['minimum_free_bytes']:raise OSError('Replication free-disk reserve')
        size=sum(p.stat().st_size for d in [RUN,OUT] for p in d.rglob('*') if p.is_file())
        if size>plan['budget']['maximum_output_bytes']:raise OSError('Replication output cap')
        stop=min(deadline,time.monotonic()+limit)
        with (RUN/(name+'.log')).open('x') as log:
            child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);write(RUN/(name+'-process.json'),dict(pid=child.pid,command=args))
            try:
                while child.poll() is None:
                    if time.monotonic()>stop:raise TimeoutError(name+' deadline')
                    if callback:callback()
                    time.sleep(1)
                if child.returncode:raise RuntimeError(name+' failed; see '+str(RUN/(name+'.log')))
                if callback:callback()
            except BaseException:
                if child.poll() is None:os.killpg(child.pid,signal.SIGKILL);child.wait()
                raise
    try:
        for a in plan['expected_artifacts']:verify(a)
        protect()
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),deadline_monotonic=deadline,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
            for seed in SEEDS:
                impl=bind(seed);p=read(PROTOCOL/str(seed)/'plan.json');ds,data,mean,std=impl.load_data(p);cal=read(verify(p['calibration']));(RUN/str(seed)).mkdir()
                write(RUN/str(seed)/'execution.json',dict(plan=artifact(PROTOCOL/str(seed)/'plan.json'),deadline_monotonic=deadline))
                status('reference_metrics',seed);impl.references(p,ds,data,mean,std,cal)
                command(f'{seed}-data-browser',[node,checker,str(RUN/str(seed)/'checks/browser-data'),'--seed',str(seed),'--mode','input','--config',CONFIG],600)
                status('historical_parity',seed);command(f'{seed}-parity',[sys.executable,script,'parity','--seed',str(seed)],600)
                status('training',seed)
                subpath=PROTOCOL/str(seed)/'formal'/(CONFIG+'.json')
                write(RUN/str(seed)/'contexts'/('formal-'+CONFIG+'.json'),dict(plan=artifact(subpath),seed=seed,gpu_uuid=plan['preferred_gpu_uuid'],deadline_monotonic=min(deadline,time.monotonic()+7200),status_path=str(RUN/str(seed)/'formal'/CONFIG/'worker_status.json'),baseline_required=False))
                seen=set()
                def preview_checks():
                    training=read(OUT/str(seed)/'training/formal'/CONFIG/'live.json')
                    for point in training['points']:
                        update=point['update']
                        if not update or update in seen:continue
                        impl.decorate_point(p,'formal',CONFIG,point,ds,data,mean,std,cal)
                        command(f'{seed}-preview-{update:04d}',[node,checker,str(RUN/str(seed)/'checks'/f'browser-{update:04d}'),'--seed',str(seed),'--mode','formal','--config',CONFIG,'--update',str(update)],600);seen.add(update)
                command(f'{seed}-training',[sys.executable,script,'train','--seed',str(seed)],7200,preview_checks);assert len(seen)==10
                sub=read(OUT/str(seed)/'live.json');sub['completed_formal']=[CONFIG];write(OUT/str(seed)/'live.json',sub);protect()
                status('full_sampling',seed);command(f'{seed}-full',[sys.executable,script,'sample','--seed',str(seed)],2700)
                command(f'{seed}-numeric',[sys.executable,script,'verify','--seed',str(seed)],600)
                command(f'{seed}-browser-full',[node,checker,str(RUN/str(seed)/'checks/browser-full'),'--seed',str(seed),'--mode','full','--config',CONFIG],600)
                sub=read(OUT/str(seed)/'live.json');sub.update(status='completed',phase='completed',completed_full=[CONFIG],progress=None);write(OUT/str(seed)/'live.json',sub);impl.publish_summary(p)
                live=read(OUT/'live.json');live['completed_seeds'].append(seed);write(OUT/'live.json',live);aggregate();protect()
            live=read(OUT/'live.json');live.update(status='completed',phase='completed',active_seed=None);write(OUT/'live.json',live);aggregate()
            write(OUT/'completion_delivery.json',dict(status='completed',trained_models=2,reused_trained_model=1,training_updates=16000,new_full_predictions=314,paired_training_seeds=3,sampling_draws_per_model=1,elapsed_seconds=time.monotonic()-started));write(RUN/'queue_status.json',dict(status='completed',elapsed_seconds=time.monotonic()-started))
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));live=read(OUT/'live.json');live.update(status='failed',phase='first_failure_stop',failure=failure);write(OUT/'live.json',live);write(RUN/'queue_status.json',dict(status='failed',failure=failure));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','train','sample','verify','parity']);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args()
    if a.action in ['prepare','execute']:globals()[a.action]()
    else:
        impl=bind(a.seed)
        if a.action=='train':impl.train('formal',CONFIG)
        elif a.action=='sample':impl.sample(CONFIG)
        elif a.action=='verify':impl.verify_full(CONFIG)
        else:impl.sample('head',parity=True)
