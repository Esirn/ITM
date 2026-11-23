#!/usr/bin/env python3
"""First predeclared acceleration-noise group, descriptive and append-only."""
import html
import numpy as np
from itm.models.mdm_correction import ROOT,read,artifact
from run_expanded_canonical_training import write

BASE=ROOT/'outputs/itm_rework/analysis/publication-robustness-20261020-v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-robustness-first-results-20261020-v1'


def main():
    if OUT.exists():raise FileExistsError(OUT)
    receipt=read(BASE/'first_delivery.json');assert receipt['status']=='passed'
    plan=read(ROOT/'docs/itm_rework/protocol/publication_robustness_20261020_v1/plan.json')
    keys=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','head_or_wrists_position_joint_proxy_m','matching_score','R_precision_top1_32candidate','jerk_absolute_m_s3','floor_penetration_mean_proxy_m']
    rows=[];data={}
    for r in plan['examples']:
        mid=r['motion_id'];old=read(BASE/'cases/absolute-20261012-20261112/clean'/(mid+'.json'));new=read(BASE/'cases/absolute-20261012-20261112/acc_noise'/(mid+'.json'))
        assert old['random_plans'][0]['random_plan_id']==new['random_plans'][0]['random_plan_id']
        rows.append(dict(motion_id=mid,source_group_id=r['source_group_id'],clean=old['metrics'],acc_noise=new['metrics'],
            differences={k:new['metrics'][k]-old['metrics'][k] for k in keys}))
    for key in keys:
        d=[r['differences'][key] for r in rows]
        data[key]=dict(clean_mean=float(np.mean([r['clean'][key] for r in rows])),noise_mean=float(np.mean([r['acc_noise'][key] for r in rows])),
            mean_difference=float(np.mean(d)),positive_sources=int(np.sum(np.array(d)>0)),negative_sources=int(np.sum(np.array(d)<0)),sources=32)
    parity=read(ROOT/'outputs/itm_rework/method/publication_robustness_authorized_20261020_v1/absolute-20261012-20261112--acc_noise/artifacts/pass.json')['parity']
    OUT.mkdir(parents=True)
    write(OUT/'results.json',dict(status='passed',first_delivery=artifact(BASE/'first_delivery.json'),rows=rows,summary=data,historical_clean_parity=parity,
        training_seed=20261012,sampling_seed=20261112,model_calls=0,semantic_reviews_added=0,
        scope='First training seed/draw, descriptive only. Main paired three-seed/three-repeat uncertainty remains pending. One fixed synthetic noise realization per source, not real-device evidence.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4))
    for ax,key,scale,label in [(axes[0],keys[0],100,'Head root-relative joint error (cm)'),(axes[1],'matching_score',1,'Matching')]:
        x=np.array([r['clean'][key] for r in rows])*scale;y=np.array([r['acc_noise'][key] for r in rows])*scale
        lo=min(x.min(),y.min());hi=max(x.max(),y.max());margin=max((hi-lo)*.05,.001)
        ax.scatter(x,y,color='#086f8c',s=25);ax.plot([lo-margin,hi+margin],[lo-margin,hi+margin],color='#64748b',linestyle='--');ax.set_xlim(lo-margin,hi+margin);ax.set_ylim(lo-margin,hi+margin);ax.set_aspect('equal',adjustable='box');ax.set_xlabel('Clean '+label);ax.set_ylabel('Noisy '+label);ax.grid(alpha=.2)
    fig.suptitle('All32 sources, first seed/draw: sigma0.1m/s2 acceleration noise')
    fig.tight_layout();fig.savefig(OUT/'noise_vs_clean.png',dpi=170);fig.savefig(OUT/'noise_vs_clean.pdf');plt.close(fig)
    columns=[(keys[0],100,'头相对误差cm'),(keys[1],1,'头相对速度误差m/s'),('matching_score',1,'Matching'),('floor_penetration_mean_proxy_m',1000,'穿透代理mm')]
    cells=[]
    for r in rows:
        values=[r['motion_id']]
        for key,scale,_ in columns:
            values += [f"{r['clean'][key]*scale:.5f}",f"{r['acc_noise'][key]*scale:.5f}",f"{r['differences'][key]*scale:+.5f}"]
        cells.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in values)+'</tr>')
    overall=[]
    for key,scale,label in columns:
        x=data[key];overall.append('<li>'+html.escape(f"{label}：干净{x['clean_mean']*scale:.6f} → 噪声{x['noise_mean']*scale:.6f}，差{x['mean_difference']*scale:+.6f}")+'</li>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>扰动首组结果</title><style>body{font:16px/1.7 system-ui;max-width:1250px;margin:24px auto;padding:0 18px;color:#163046}table{border-collapse:collapse;width:100%}td,th{padding:6px;border:1px solid #d8e0e8}.scroll{overflow:auto}img{width:100%}</style><a href="/static/robustness-review.html">32来源同步动作、噪声和误差时间曲线</a> · <a href="results.json">全部来源数值JSON</a><h1>加速度噪声首组：固定32来源的干净／扰动成对结果</h1><p>仅绝对编码的第一训练种子20261012、第一采样20261112。每轴σ=0.1m/s²噪声、每来源一份冻结实现；同文本、MDM噪声、时间戳、完整GT和长度，全部32来源保留。其他种子、安装偏差、缺失和ControlNet式结果仍在进行，不能据此判最终鲁棒性。</p><ul>'''+''.join(overall)+'''</ul><p>差值为扰动−干净，以上误差／Matching／穿透通常越低越好；首组不作跨种子显著性结论。图中每点一个来源，虚线是完全相同；点离线越远表示变化越大，不能将变化小直接推广为真实设备可靠。关节指标不等于安装点闭环。</p><img src="noise_vs_clean.png" alt="全部32来源的干净与噪声头部误差、文本匹配散点"><a href="noise_vs_clean.pdf">PDF</a><p>数值和实际浏览器首组核验已通过，历史干净重放身份在JSON保留。人工动作语义待审；不挑选最好或最差样本代表均值，不据此改变噪声幅度、模型、系数或checkpoint。</p><div class="scroll"><table><thead><tr><th>ID</th>'''+''.join('<th>'+html.escape(label+' '+v)+'</th>' for _,_,label in columns for v in ['干净','噪声','差'])+'''</tr></thead><tbody>'''+''.join(cells)+'''</tbody></table></div></html>'''
    (OUT/'index.html').write_text(page)
    print(dict(status='passed',sources=32,summary=data,model_calls=0),flush=True)


if __name__=='__main__':main()
