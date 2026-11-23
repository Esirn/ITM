#!/usr/bin/env python3
"""Test provenance and caption/header audit only; never creates paired inputs."""
import html,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT,read,artifact,verify
from itm.data.caption_time import parse_timed_caption,caption_interval
from run_expanded_canonical_training import write

OUT=ROOT/'outputs/itm_rework/analysis/publication-test-readiness-20261020-v1'


def main():
    if OUT.exists():raise FileExistsError(OUT)
    start=time.monotonic()
    origins_path=ROOT/'docs/itm_rework/protocol/source_audit_20260924_v1/source_intervals.jsonl'
    origins=[__import__('json').loads(x) for x in origins_path.read_text().splitlines() if x.strip()]
    manifests={}
    for name in ['test','test_standard_imu']:
        p=ROOT/f'outputs/manifests_full/{name}.jsonl';manifests[name]=[__import__('json').loads(x) for x in p.read_text().splitlines() if x.strip()]
    motion={r['motion_id']:r for r in manifests['test']};imu={r['motion_id']:r for r in manifests['test_standard_imu']}
    test=[r for r in origins if r['split']=='test'];assert len(test)==len(imu)==1333
    groups=defaultdict(set);physical=defaultdict(set)
    for r in origins:
        groups[r['source_group_id']].add(r['split']);physical[str(Path(r['resolved_source_path']).resolve())].add(r['split'])
    development=read(ROOT/'outputs/itm_rework/data/publication_inputs_20261014_v1/dataset.json')
    dev_ids={r['motion_id'] for r in development['records']};dev_groups={r['source_group_id'] for r in development['records']}
    assert not dev_ids & set(imu)
    # Historical mentions are provenance leads, not proof of model use or non-use.
    historical={};files=sorted((ROOT/'docs/itm_rework/protocol').rglob('plan.json'))+sorted((ROOT/'docs/itm_rework/protocol').rglob('package.json'))
    for p in files:
        if time.monotonic()-start>300:raise TimeoutError('Five-minute metadata budget')
        d=read(p);stack=[d];seen=set()
        while stack:
            v=stack.pop()
            if isinstance(v,dict):
                mid=v.get('motion_id')
                if isinstance(mid,str) and mid in imu:seen.add(mid)
                stack.extend(v.values())
            elif isinstance(v,list):stack.extend(v)
        for mid in seen:historical.setdefault(mid,[]).append(str(p.relative_to(ROOT)))
    rows=[];counts=Counter();annot=0
    for r in sorted(test,key=lambda x:x['motion_id']):
        mid=r['motion_id'];record=motion[mid];legacy=imu[mid];vec=np.load(record['joint_vec_path'],mmap_mode='r',allow_pickle=False)
        assert vec.ndim==2 and vec.shape[1]==263;frames=len(vec);del vec
        text=Path(record['text_path']);captions=[];full=[]
        for i,line in enumerate(text.read_text().splitlines()):
            if not line.strip():continue
            entry=dict(caption_index=i)
            try:
                c=parse_timed_caption(line);interval=caption_interval(c,frames)
                entry.update(caption=c.text,tokens=c.tokens,interval=interval,status='valid_tags_and_feature_interval')
                if interval['annotation_kind']=='full_clip_sentinel':full.append(entry)
            except ValueError as e:entry.update(status='invalid_tags_or_feature_interval',reason=str(e),raw_line=line)
            captions.append(entry);annot+=1
        exclusive=groups[r['source_group_id']]=={'test'} and physical[str(Path(r['resolved_source_path']).resolve())]=={'test'}
        ready_header=exclusive and 40<=frames<=196 and bool(full) and r['source_group_id'] not in dev_groups
        native=Path(r['resolved_source_path']).is_file();oldnative=Path(legacy['source_path']).is_file()
        counts['origins']+=1;counts['native_available']+=native or oldnative;counts['cached_legacy_IMU_available']+=Path(legacy['imu_path']).is_file()
        counts['source_exclusive_to_original_test']+=exclusive;counts['source_overlaps_current_development']+=r['source_group_id'] in dev_groups
        counts['preliminary_header_caption_candidates']+=ready_header
        counts['sources_with_historical_plan_mentions']+=mid in historical
        rows.append(dict(motion_id=mid,source_group_id=r['source_group_id'],frames=frames,native_path=r['resolved_source_path'],native_available=native or oldnative,
            source_splits=sorted(groups[r['source_group_id']]),source_exclusive_to_test=exclusive,overlaps_current_development=r['source_group_id'] in dev_groups,
            annotations=captions,full_caption_count=len(full),preliminary_header_caption_candidate=ready_header,
            caption_artifact=artifact(text),feature_header=dict(path=record['joint_vec_path'],shape=[frames,263],access='mmap header only, no feature values used'),
            prior_processing=dict(source_index_previously_audited=True,legacy_standard_IMU_previously_constructed=Path(legacy['imu_path']).is_file(),
                explicit_plan_mentions=historical.get(mid,[]),model_training_or_generation_use='not_certified_by_this_metadata_scan',
                MDM_pretraining_unseen='not_established'),semantic_review='pending',canonical_time_support='unverified_native_unavailable' if not(native or oldnative) else 'requires_native_full_audit',
            formal_test_admitted=False))
    assert counts['origins']==1333
    OUT.mkdir(parents=True)
    result=dict(status='metadata_audit_completed',counts=dict(counts),annotation_reads=annot,scanned_historical_plans=len(files),formal_test_sources_admitted=0,
        target_upper_bound=512,selection_committed=False,rows=rows,budget=dict(maximum_seconds=300,sources=1333,model_calls=0,FK_calls=0,new_paired_inputs=0,training_updates=0),
        sources=[artifact(origins_path),artifact(ROOT/'outputs/manifests_full/test.jsonl'),artifact(ROOT/'outputs/manifests_full/test_standard_imu.jsonl')],
        scope='Metadata-only readiness, not formaltest construction or historical-model non-use certification. Legacy standard caches do not replace canonical GT-coordinate and endpoint audit.',
        blocker='Raw AMASS motion sources unavailable at registered and legacy roots; native timing/endpoint/FK cannot be certified. No fallback cache rebuild or test-source substitution.',
        exposure_record='This audit reads test captions and feature headers for preparation; no model scoring, no sample selection based on generation, no human semantic approval.')
    write(OUT/'audit.json',result)
    rows_html=[]
    for r in rows:
        valid=[c['caption'] for c in r['annotations'] if 'caption' in c]
        cells=[r['motion_id'],str(r['frames']),str(r['source_exclusive_to_test']),str(r['preliminary_header_caption_candidate']),str(r['native_available']),r['source_group_id'],' / '.join(valid)]
        rows_html.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in cells)+'</tr>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>正式test准备审计</title><style>body{font:15px/1.7 system-ui;max-width:1350px;margin:24px auto;padding:0 18px;color:#163046}table{border-collapse:collapse;width:100%}td,th{padding:6px;border:1px solid #d8e0e8}input{padding:9px;width:80%}.scroll{overflow:auto}</style><a href="/">首页</a> · <a href="audit.json">1333来源、全部标注及历史状态JSON</a><h1>正式test：元数据已审计，原始AMASS仍不可读</h1><p>原test清单1333条；当前可读原始来源 '''+str(counts['native_available'])+'''，历史标准IMU缓存可读 '''+str(counts['cached_legacy_IMU_available'])+'''。技术完整test准入0，不使用旧缓存代替原始坐标／时钟／端点验证，不调换train/val，不做生成或按生成挑来源。</p><p>来源仅属于原test的条目 '''+str(counts['source_exclusive_to_original_test'])+'''；无跨划分来源且具有完整caption、40～196特征帧的初步候选 '''+str(counts['preliminary_header_caption_candidates'])+'''。这是元数据计数，原生时间支持未核验，尚未冻结512来源选择。当前开发集来源重叠条目 '''+str(counts['source_overlaps_current_development'])+'''。</p><p>历史源索引和标准IMU缓存说明test曾被预处理；另扫描'''+str(len(files))+'''份历史plan/package的显式motion_id，相关记录在JSON。未由这次扫描认证“从未训练／生成”或MDM预训练未见，也不将来源隔离当成跨受试者测试。本次新增暴露仅为标注／特征头审计，0模型调用、0FK、0新配对输入。</p><p>需恢复原生数据根目录 <code>/home/a200/mount/a40/datasets/AMASS</code> 或提供新根目录，再核验原始数组、端点、固定train归一化及未审标注。人工语义审阅待完成，下表不展示未经认证的IMU／GT对齐动画。扰动实验可继续复用已冻结开发输入。</p><label>搜索ID／文本／来源<input id="query"></label><p id="count"></p><div class="scroll"><table><thead><tr><th>ID</th><th>特征帧</th><th>仅test来源</th><th>初步候选</th><th>原始可读</th><th>来源</th><th>完整标注</th></tr></thead><tbody>'''+''.join(rows_html)+'''</tbody></table></div><script>const rows=[...document.querySelectorAll('tbody tr')];function search(){let n=0;for(const r of rows){r.hidden=!r.textContent.toLowerCase().includes(document.getElementById('query').value.toLowerCase());if(!r.hidden)n++;}document.getElementById('count').textContent='显示 '+n+' / '+rows.length;}document.getElementById('query').oninput=search;search();</script></html>'''
    (OUT/'index.html').write_text(page)
    print(dict(status=result['status'],counts=dict(counts),annotation_reads=annot,scanned_historical_plans=len(files),elapsed_seconds=time.monotonic()-start),flush=True)


if __name__=='__main__':main()
