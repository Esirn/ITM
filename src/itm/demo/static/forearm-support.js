'use strict';
const path='/analysis-assets/arm-support-20261202-v1/';
const el=id=>document.getElementById(id);
const doseLabels={text:'文本优先 0.25',fixed:'固定 0.5',demo:'示范优先 1',selected:'按 IMU 选档',same_dose_mix:'相同档位比例、独立分配'};
const methods={duration:'仅时长',acceleration:'加速度＋时长',orientation:'朝向＋时长',combined:'加速度、朝向＋时长'};
let results,examples,replication,ablation,sourceCaptions,version=0;
async function get(url){const r=await fetch(url);if(!r.ok)throw Error('读取失败 '+url+' ('+r.status+')');return r.json();}
function matrix(id,heads,rows){
    const t=document.createElement('table'),h=t.createTHead().insertRow();
    for(const label of heads){const th=document.createElement('th');th.textContent=label;h.append(th);}
    const b=t.createTBody();
    for(const row of rows){const tr=b.insertRow();for(const v of row)tr.insertCell().textContent=v;}
    el(id).replaceChildren(t);
}
function curve(title,x,values){
    const fig=document.createElement('figure'),caption=document.createElement('figcaption'),canvas=document.createElement('canvas');
    caption.textContent=title;canvas.width=420;canvas.height=165;canvas.setAttribute('aria-label',title);
    const ctx=canvas.getContext('2d'),min=Math.min(...values.flat(),0),max=Math.max(...values.flat(),min+.01);
    const px=t=>45+350*t/x.at(-1),py=y=>132-110*(y-min)/(max-min);
    ctx.font='12px sans-serif';ctx.fillStyle='#475569';
    for(const v of [min,(max+min)/2,max]){
        ctx.fillText(v.toFixed(2),2,py(v)+3);ctx.beginPath();ctx.strokeStyle='#dae0e4';ctx.moveTo(45,py(v));ctx.lineTo(395,py(v));ctx.stroke();
    }
    for(const j of [0,1]){
        ctx.beginPath();ctx.lineWidth=1.8;ctx.strokeStyle=['#245382','#aa4c19'][j];
        values.forEach((v,i)=>{if(i)ctx.lineTo(px(x[i]),py(v[j]));else ctx.moveTo(px(x[i]),py(v[j]));});ctx.stroke();
    }
    ctx.fillText('0 s',44,154);ctx.fillText(x.at(-1).toFixed(1)+' s',370,154);
    fig.append(caption,canvas);return fig;
}
async function render(){
    const seq=++version,tag=el('target').value,mid=el('mid').value;
    const sample=examples.find(x=>x.mid===mid),fit=results.metrics,pol=results.policy[tag];
    const url=new URL(location.href);url.searchParams.set('task',tag);url.searchParams.set('mid',mid);history.replaceState(null,'',url);
    el('prevalence').textContent='几何标签阳性：训练 '+results.positive.train[tag]+'/1280，验证 '+results.positive.val[tag]+'/157。命中、误报、漏报三列使用固定 0.5 阈值。';
    matrix('classification',['输入','AP','AUROC','Brier ↓','命中','误报','漏报'],Object.entries(methods).map(([k,name])=>{
        const v=fit[k][tag];return[name,v.ap.toFixed(3),v.auc.toFixed(3),v.brier.toFixed(3),v.tp,v.fp,v.fn];
    }));
    el('bandSection').hidden=tag!=='repeat';
    if(tag==='repeat'){
        matrix('bandTable',['输入','特征数','AP','AUROC'],Object.entries({energy:'时长＋两侧加速度 RMS',no_band:'去掉频带能量',full:'全部特征'}).map(([key,label])=>{
            const m=ablation.metric[key];return [label,m.features,m.ap.toFixed(3),m.auc.toFixed(3)];
        }));
        const v=ablation.paired_ap_delta.full_minus_no_band,w=ablation.paired_ap_delta.full_minus_energy;
        const fmt=x=>x.mean.toFixed(3)+' ['+x.ci95.map(z=>z.toFixed(3)).join(', ')+']';
        el('bandEffect').textContent='完整减去频带：AP 差 '+fmt(v)+'；完整减时长和加速度 RMS：'+fmt(w)+'。区间对验证来源进行配对重采样，保持正负例数。';
    }
    const prob=sample.scores[tag],choice=prob<=.3?'text':prob>=.7?'demo':'fixed';
    const behavior=tag==='up'?'双腕同时在头上的帧占比':'双腕均至少两峰的动作比例';
    el('sourceResult').textContent=mid+' · 加速度＋朝向模型得分 '+prob.toFixed(3)+' · 参考骨架'+(sample.labels[tag]?'达到':'未达到')+'几何阈值 · 对应 '+doseLabels[choice]+'。来源的原始标注：'+sourceCaptions.captions[mid];
    matrix('modes',['设置',behavior,'左右 RMSE (m/s²)','全身 jerk (m/s³)'],Object.entries(doseLabels).map(([k,name])=>{
        const v=pol.means[k];return[name,(100*v[0]).toFixed(1)+'%',v[1].toFixed(2),v[2].toFixed(1)];
    }));
    const e=pol.difference.same_dose_mix;
    const fmt=(s,n)=>(s.mean*n).toFixed(2)+' ['+s.ci95.map(v=>(v*n).toFixed(2)).join(', ')+']';
    el('paired').textContent='按 IMU 选档减独立分配，文本行为 '+fmt(e.behavior,100)+' 个百分点，佩戴点误差 '+fmt(e.rmse,1)+' m/s²。三档来源数分别为 '+Object.values(pol.counts).join(' / ')+'。';
    el('replay').replaceChildren();
    if(sample.archive || (tag==='repeat' && replication.ids.includes(mid))){
        const link=document.createElement('a');
        link.href=sample.archive?'/static/arm-priority.html?task='+tag+'&mid='+mid:'/static/forearm-support-replication.html?mid='+mid;
        link.textContent='查看此来源三档生成动作与腕高曲线';el('replay').append(link);
    }
    const data=await get(path+'traces/'+mid+'.json');
    if(seq!==version)return;
    el('plots').replaceChildren(curve('输入 · 加速度模长 (m/s²)',data.t,data.accel),
        curve('输入 · 传感器第一轴在竖直方向的投影',data.t,data.vertical_axis),
        curve(tag==='up'?'参考 · 手腕相对头部的高度 (m)':'参考 · 手腕相对胸部的高度 (m)',data.t,data[tag==='up'?'head':'chest']));
    el('status').textContent='已完成 · 1280 个训练来源 · 157 个验证来源';
}
async function start(){
    [results,examples,replication,ablation,sourceCaptions]=await Promise.all([get(path+'summary.json'),get(path+'validation.json'),get('/analysis-assets/arm-support-replication-20261202-v1/plan.json'),get('/analysis-assets/arm-repeat-features-20261202-v1/summary.json'),get(path+'source_captions.json')]);
    const params=new URLSearchParams(location.search);
    el('target').value=params.get('task')==='up'?'up':'repeat';
    examples.forEach(s=>el('mid').add(new Option(s.mid,s.mid)));
    el('mid').value=examples.some(r=>r.mid===params.get('mid'))?params.get('mid'):'007635';
    el('mid').onchange=el('target').onchange=()=>render().catch(fail);await render();
}
function fail(e){el('status').textContent=e.message;}
start().catch(fail);
