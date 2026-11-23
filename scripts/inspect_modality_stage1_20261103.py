#!/usr/bin/env python3
"""Post-hoc failure inspection of existing results; never showcase selection."""
import json,time,textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itm.models.mdm_correction import ROOT,read,artifact
from run_expanded_canonical_training import write

OUT=ROOT/'outputs/itm_rework/analysis/modality-stage1-20261103-v1'


def main():
    dest=OUT/'inspection';dest.mkdir(exist_ok=False);start=time.monotonic();data=read(OUT/'failure_census.json')
    rows=data['rows'];consistency=[]
    for source in data['sources']:
        mid=source['motion_id'];selected=[r for r in rows if r['motion_id']==mid]
        mdm={r['sampling_seed']:r['metrics'] for r in selected if r['arm']=='MDM'}
        cn=[r for r in selected if r['arm']=='controlnet'];assert len(cn)==9 and len(mdm)==3
        head=[r['metrics']['observed_relative_position_mean_m']-mdm[r['sampling_seed']]['observed_relative_position_mean_m'] for r in cn]
        matching=[r['metrics']['matching_score']-mdm[r['sampling_seed']]['matching_score'] for r in cn]
        consistency.append(dict(motion_id=mid,head_worse_1cm_draws=sum(v>.01 for v in head),matching_worse_025_draws=sum(v>.25 for v in matching),
            control_matching_tradeoff_draws=sum(a<-.01 and b>.25 for a,b in zip(head,matching)),comparisons=9,
            head_differences_m=head,matching_differences=matching))
    ranked=data['ranked_review'];chosen=list(dict.fromkeys([ranked['local_pair_error_worse'][0],ranked['matching_worse'][0],ranked['control_matching_tradeoff'][0],
        *ranked['reduced_head_activity'][:2],ranked['high_jerk_proxy'][0]]))
    edges=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,13),(13,16),(16,18),(18,20),(9,14),(14,17),(17,19),(19,21)]
    panels=[]
    for mid in chosen:
        detail=read(OUT/'cases'/(mid+'.json'));source=detail['source']
        paths=[ROOT/f'outputs/itm_rework/analysis/publication-head-full-20261014-v1/GT/{mid}.json',
               ROOT/f'outputs/itm_rework/analysis/publication-head-full-20261014-v1/cases/MDM-0-20261112/{mid}.json',
               ROOT/f'outputs/itm_rework/analysis/publication-controlnet-full-20261016-v1/cases/controlnet-20261012-20261112/{mid}.json']
        pages=[read(p) for p in paths];motions=[np.asarray(p['motion'],dtype=float) for p in pages];frames=len(motions[0]);assert all(len(m)==frames for m in motions)
        indices=np.round(np.linspace(0,frames-1,8)).astype(int)
        # Same projection and scale for all three methods; centerXZ per frame, retain world height.
        displayed=[]
        for motion in motions:
            p=motion.copy();p[:,:,0]-=p[:,0:1,0];p[:,:,2]-=p[:,0:1,2]
            horizontal=np.cos(.45)*p[:,:,0]-np.sin(.45)*p[:,:,2]
            vertical=p[:,:,1]*np.cos(.12)-(np.sin(.45)*p[:,:,0]+np.cos(.45)*p[:,:,2])*np.sin(.12)
            displayed.append(np.stack([horizontal,vertical],-1))
        allpoints=np.concatenate([p[indices].reshape(-1,2) for p in displayed]);xmin,xmax=allpoints[:,0].min()-.08,allpoints[:,0].max()+.08;ymin,ymax=min(-.1,allpoints[:,1].min()-.05),allpoints[:,1].max()+.08
        fig,axes=plt.subplots(3,8,figsize=(16,7.4));fig.subplots_adjust(top=.82,bottom=.06,hspace=.13,wspace=.02)
        cap='\n'.join(textwrap.wrap(source['caption'],110));fig.suptitle(f'{mid} | FAILURE INSPECTION | train 20261012 / draw 20261112\n{cap}\nGreen: left arm; orange: right arm; world height retained; XZ centered per frame',fontsize=11)
        for row,(name,points) in enumerate(zip(['GT','MDM text','ControlNet'],displayed)):
            for col,index in enumerate(indices):
                ax=axes[row,col];pp=points[index]
                for a,b in edges:
                    color='#16a34a' if a in [13,16,18] or b in [13,16,18,20] else '#ea580c' if a in [14,17,19] or b in [14,17,19,21] else '#475569'
                    ax.plot(pp[[a,b],0],pp[[a,b],1],color=color,lw=1.7)
                ax.scatter(*pp[15],color='#0e7490',s=12);ax.axhline(0,color='#cbd5e1',lw=.6);ax.set_xlim(xmin,xmax);ax.set_ylim(ymin,ymax);ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
                for spine in ax.spines.values():spine.set_visible(False)
                if row==0:ax.set_title(f'{index/20:.2f}s',fontsize=9)
                if col==0:ax.set_ylabel(name,fontsize=11)
        png=dest/(mid+'.png');pdf=dest/(mid+'.pdf');fig.savefig(png,dpi=140);fig.savefig(pdf);plt.close(fig)
        c=next(v for v in consistency if v['motion_id']==mid)
        panels.append(dict(motion_id=mid,caption=source['caption'],flagged_source_summary=source,draw_consistency=c,
            input_pages=[artifact(p) for p in paths],figure=artifact(png),pdf=artifact(pdf),frame_indices=indices.tolist()))
    result=dict(status='passed',sources=157,comparisons_per_source=9,consistency=consistency,
        selected=panels,selection='post-hoc worst-ranked failure inspection; not representative showcase, no model/parameter selection',
        all9_head_worse_1cm_sources=sum(v['head_worse_1cm_draws']==9 for v in consistency),
        all9_matching_worse_025_sources=sum(v['matching_worse_025_draws']==9 for v in consistency),
        all9_control_matching_tradeoff_sources=sum(v['control_matching_tradeoff_draws']==9 for v in consistency),
        elapsed_seconds=time.monotonic()-start,human_semantics_certified=False)
    write(dest/'results.json',result)
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>强基线异常候选快照</title><body style="max-width:1500px;margin:auto;font-family:sans-serif"><h1>后验异常回看，不是精选展示</h1><p>按预先定义旗标的最差排名选六条，只用于定位失败；总体分母仍为157。固定训练20261012／采样20261112，8个均匀时刻。绿色左臂、橙色右臂，保留世界高度；快照不能取代完整播放。</p><p><a href="/static/modality-stage1-20261103.html">返回全部157来源同步动作与测量链</a> · <a href="results.json">逐来源九次对照一致性</a></p>'
    import html as h
    for p in panels:
        c=p['draw_consistency'];html+=f'<h2>{p["motion_id"]} · {h.escape(p["caption"])}</h2><p>九次配对对照：头误差退步&gt;1cm {c["head_worse_1cm_draws"]}/9；Matching退步&gt;0.25 {c["matching_worse_025_draws"]}/9；控制改善而Matching退步 {c["control_matching_tradeoff_draws"]}/9。</p><img style="width:100%" src="{p["motion_id"]}.png" alt="{p["motion_id"]}八时刻动作快照"><a href="{p["motion_id"]}.pdf">PDF</a>'
    (dest/'index.html').write_text(html+'</body></html>');print(json.dumps(dict(status='passed',sources=157,figures=len(panels),selected=chosen)),flush=True)


if __name__=='__main__':main()
