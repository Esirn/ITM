'use strict';
const firstRoot='/analysis-assets/arm-support-replication-20261202-v1/';
const secondRoot='/analysis-assets/arm-support-replication-draw2-20261202-v1/';
const secondDraw=new URLSearchParams(location.search).get('draw')==='20261114';
const replicationRoot=secondDraw?secondRoot:firstRoot;
const physicalGPU=secondDraw?0:1;
const labels={text:'文本优先 · 0.25',fixed:'固定 · 0.5',demo:'示范优先 · 1'};
const columns={both_repeat:'双腕均重复 (0–1)',bilateral_peaks:'双侧峰数',mean_side_rmse:'左右 RMSE (m/s²)',jerk:'全身 jerk (m/s³)',knee_p90_deg:'膝屈角 P90 (°)'};
const elem=id=>document.getElementById(id);
let plan,sourceCaptions,progress,reported=0,pairedReported=0;
elem('draw').value=secondDraw?'20261114':'20261112';
elem('gpuLog').href=replicationRoot+'gpu'+physicalGPU+'.log';
elem('draw').onchange=()=>{
    const u=new URL(location.href);u.searchParams.set('draw',elem('draw').value);
    u.searchParams.set('mid',elem('source').value);location.href=u.href;
};
async function retrieve(file,root=replicationRoot){
    const r=await fetch(root+file,{cache:'no-store'});if(!r.ok)throw Error(file+' HTTP '+r.status);return r.json();
}
function sourceReady(mid){return plan.ids.indexOf(mid)>=0 && progress.done>=3*(plan.ids.indexOf(mid)+1);}
function sourceView(sample){
    drawArmCurves(sample && {motions:{gt:sample.gt,...sample.motions}},{gt:'来源示范',...labels});
    const mid=elem('source').value;
    elem('explain').textContent=mid+' · 双腕重复得分 '+plan.source_scores[mid].toFixed(3)+'；按冻结规则选 '+labels[plan.choices[mid]]+'。左栏原始示范的标注：'+sourceCaptions.captions[mid];
    elem('sourceInput').href='/static/forearm-support.html?task=repeat&mid='+mid;
}
function population(means,target='summary'){
    const t=document.createElement('table'),head=t.createTHead().insertRow();
    for(const label of ['设置','双腕重复率','左右 RMSE (m/s²)','全身 jerk (m/s³)']){
        const th=document.createElement('th');th.textContent=label;head.append(th);
    }
    const body=t.createTBody();
    for(const [k,label] of Object.entries({...labels,selected:'按 IMU 选档',same_dose_mix:'等比例独立分配'})){
        const v=means[k],row=body.insertRow();
        [label,(100*v.both_repeat).toFixed(1)+'%',v.mean_side_rmse.toFixed(2),v.jerk.toFixed(1)].forEach(x=>row.insertCell().textContent=x);
    }
    elem(target).replaceChildren(t);
}
function sourceMeans(rows){
    const n=rows.length,means={},weights={};
    for(const m of Object.keys(labels)){
        weights[m]=rows.filter(r=>r.chosen===m).length/n;
        means[m]={};
        for(const k of Object.keys(columns))means[m][k]=rows.reduce((s,r)=>s+r.metrics[m][k],0)/n;
    }
    means.selected={};means.same_dose_mix={};
    for(const k of Object.keys(columns)){
        means.selected[k]=rows.reduce((s,r)=>s+r.metrics[r.chosen][k],0)/n;
        means.same_dose_mix[k]=Object.keys(labels).reduce((s,m)=>s+weights[m]*means[m][k],0);
    }
    return means;
}
async function refreshReplication(){
    if(!plan)[plan,sourceCaptions]=await Promise.all([retrieve('plan.json'),retrieve('source_captions.json','/analysis-assets/arm-support-20261202-v1/')]);
    progress=await retrieve('progress.json');
    const eta=progress.status==='completed'?'已完成':progress.status==='loading'?'正在加载':'预计剩余 '+Math.ceil(progress.eta_seconds/60)+' 分钟';
    elem('status').textContent=progress.error || '物理 GPU '+physicalGPU+' · '+progress.done+'/'+progress.total+' · '+eta;
    const status=await retrieve('progress.json',secondDraw?firstRoot:secondRoot);
    const count=5*Math.floor(Math.min(status.done,progress.done)/15);
    if(count>pairedReported){
        const rows=await Promise.all([firstRoot,secondRoot].flatMap(root=>plan.ids.slice(0,count).map(mid=>retrieve('records/'+mid+'.json',root))));
        population(sourceMeans(rows),'pooled');pairedReported=count;elem('pooledSection').hidden=false;
        elem('pooledEffect').textContent='两次采样都已完成的前 '+count+' / 29 个来源。最终区间在全部来源完成后更新。';
    }
    if(progress.status==='completed'){
        const report=await retrieve('summary.json');
        population(report.means);
        const value=report.effects.same_dose_mix,fmt=(s,n)=>(s.mean*n).toFixed(2)+' ['+s.ci95.map(x=>(x*n).toFixed(2)).join(', ')+']';
        elem('policyEffect').textContent='按 IMU 选档减等比例独立分配：双腕重复率 '+fmt(value.both_repeat,100)+' 个百分点，佩戴点误差 '+fmt(value.mean_side_rmse,1)+' m/s²。';
        elem('summaryTitle').textContent='当前种子 · 全部 29 个来源';
        if(status.status!=='completed')return false;
        const response=await fetch(secondRoot+'pooled.json',{cache:'no-store'});
        if(!response.ok)return false;
        const pooled=await response.json();population(pooled.means,'pooled');elem('pooledSection').hidden=false;
        const contrast=pooled.effects.same_dose_mix;
        elem('pooledEffect').textContent='先在每个来源内平均两个种子，再比较选档与同频率独立分配。双腕重复率变化 '+fmt(contrast.both_repeat,100)+' 个百分点，佩戴点误差变化 '+fmt(contrast.mean_side_rmse,1)+' m/s²。';
        return true;
    }
    const n=Math.floor(progress.done/15)*5;
    if(n>reported){
        const rows=await Promise.all(plan.ids.slice(0,n).map(mid=>retrieve('records/'+mid+'.json')));
        reported=n;population(sourceMeans(rows));elem('summaryTitle').textContent='前 '+n+' / 29 个来源';
    }
    return false;
}
window.forearmSchedule={root:replicationRoot,plan:replicationRoot+'plan.json',methods:labels,metricColumns:columns,
    reviewReady:sourceReady,refresh:refreshReplication,onSample:sourceView};
