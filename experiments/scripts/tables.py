"""Export long-form tables, preserving each source population and dispersion."""
import csv,json,hashlib,sys
from pathlib import Path
EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parent
AN=ROOT/'outputs/itm_rework/analysis'
sources={}
def load(path):
    content=path.read_bytes()
    sources[str(path.relative_to(ROOT))]=hashlib.sha256(content).hexdigest()
    return json.loads(content)

def export(name,entries):
    with (EXP/'results'/(name+'.csv')).open('w') as f:
        writer=csv.writer(f);writer.writerow(['method','condition','sources','metric','estimate','training_seed_sd','source_ci95'])
        for method,condition,n,metrics in entries:
            for k,v in metrics.items():
                if isinstance(v,dict) and 'mean' in v:writer.writerow([method,condition,n,k,v['mean'],v.get('training_seed_std'),v.get('source_bootstrap95CI')])
                elif isinstance(v,(int,float)):writer.writerow([method,condition,n,k,v,None,None])
t=load(AN/'publication-test-direct-results-20261023-v2/results.json')
assert not t['formal_test_admitted']
export('table1_model',[(r['arm'],'archived 512',r['sources'],dict(r['metrics'],**t['FID_summary'].get(r['arm'],{}))) for r in t['summary']])
for name,dirname in [('table2_temporal','publication-temporal-results-20261019-v1'),('table2_injection','publication-injection-results-20261019-v1'),('table3_sensor','publication-sensor-results-20261020-v1'),('table1_multimodality','publication-multimodality-20261019-v1')]:
    multi='multimodality' in name
    x=load(AN/dirname/('summary.json' if multi else 'results.json'))
    export(name,[(arm,'frozen validation',32 if multi else 157,m) for arm,m in x['summary'].items()])
x=load(AN/'publication-robustness-completed-20261021-v1/results.json')
export('table5_robustness',[(r['arm'],r['variant'],r['sources'],r['metrics']) for r in x['summary']])
x=load(AN/'overnight-control-20261104-v3/results.json')
for scope,rows in x['summary'].items():
    if isinstance(rows,list) and rows and 'metrics' in rows[0]:
        export('table4_'+scope,[(r['arm'],scope,r['sources'],r['metrics']) for r in rows])
ds=ROOT/'outputs/itm_rework/data'
trainval=load(ds/'transpose_sites_inputs_20261104_v1/dataset.json')
test=load(ds/'publication_test_inputs_20261021_v1/dataset.json')
sets={split:{r['source_group_id'] for r in manifest['records'] if r['split']==split} for split,manifest in [('train',trainval),('val',trainval),('test',test)]}
assert [len(sets[s]) for s in ['train','val','test']]==[1280,157,512]
assert all(not sets[a]&sets[b] for a,b in [('train','val'),('val','test'),('train','test')])
assert len(set(t['source_ids']))==512
(EXP/'results/provenance.json').write_text(json.dumps(dict(source_sha256=sources,source_counts={k:len(v) for k,v in sets.items()},python=sys.version,formal_test_admitted=t['formal_test_admitted']),indent=2)+'\n')
