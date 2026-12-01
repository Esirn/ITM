'use strict';
const pairingBase='/analysis-assets/arm-imu-pairing-20261201-v1/';
const requestedTask=new URLSearchParams(location.search).get('task');
const pairingTask=['a_raise','b_raise','a_side','b_side'].includes(requestedTask)?requestedTask:'a_raise';
const pairingMethods={off:'仅文本',half:'文本＋双前臂 IMU'};
const pairingFields={both_repeat:'双腕重复 (0–1)',bilateral_peaks:'双侧峰数',bilateral_range:'升降幅度 (m)',
    torso_wrist_speed:'相对腕速 (m/s)',mean_side_rmse:'左右平均 RMSE (m/s²)',relative_accel_rmse:'左右差 RMSE (m/s²)',jerk:'全身 jerk (m/s³)'};
let pairingPlan, pairingProgress=[];
async function pairingRead(path, optional=false) {
    const r=await fetch(pairingBase+path,{cache:'no-store'});
    if(optional && r.status===404)return null;
    if(!r.ok)throw Error('无法读取 '+path+' (HTTP '+r.status+')');
    return r.json();
}
async function refreshPairing() {
    if(!pairingPlan)pairingPlan=await pairingRead('plan.json');
    pairingProgress=await Promise.all([0,1].map(i=>pairingRead(i+'/progress.json',true)));
    document.getElementById('status').textContent=pairingProgress.map((s,i)=>{
        if(!s)return 'GPU '+i+' · 等待启动';
        const state=s.error || (s.status==='completed'?'完成':s.status==='loading'?'正在加载':'预计剩余 '+Math.ceil(s.eta_seconds/60)+' 分钟');
        return 'GPU '+i+' · '+s.done+'/'+s.total+' · '+state;
    }).join('　');
    if(!pairingProgress.every(s=>s?.status==='completed'))return false;
    const report=await pairingRead('summary.json',true);
    if(!report)return false;
    document.getElementById('summary').replaceChildren(table(report.cells[pairingTask]));
    const req=pairingTask.split('_')[1];
    const pooled=report.imu_effect['pooled_'+req];
    const grid=document.createElement('table'),head=grid.createTHead().insertRow();
    for(const label of ['指标','变化量','95% 区间']){
        const cell=document.createElement('th');cell.textContent=label;head.append(cell);
    }
    const body=grid.createTBody();
    for(const field of ['both_repeat','torso_wrist_speed','mean_side_rmse','jerk']){
        const percent=field==='both_repeat',scale=percent?100:1;
        const fmt=n=>(n*scale).toFixed(percent?1:2);
        const value=pooled[field],row=body.insertRow();
        for(const text of [percent?'双腕重复率 (百分点)':pairingFields[field],fmt(value.mean),value.ci95.map(fmt).join(' 至 ')])row.insertCell().textContent=text;
    }
    document.getElementById('effects').replaceChildren(grid);
    const audit=await pairingRead('audit.json',true);
    if(!audit)return false;
    showSourceGroups(audit.by_source_tradeoffs[req]);
    return true;
}
function showSourceGroups(groups){
    const content=document.createDocumentFragment();
    for(const [sensor,sensorLabel] of Object.entries({lower:'佩戴点误差下降',higher:'佩戴点误差上升',equal:'佩戴点误差持平'})){
        for(const [text,textLabel] of Object.entries({better:'文本指标改善',tie:'文本指标持平',worse:'文本指标退步'})){
            const ids=groups[sensor+'_'+text];
            if(!ids.length)continue;
            const box=document.createElement('details'),title=document.createElement('summary');
            title.textContent=sensorLabel+'、'+textLabel+' · '+ids.length+' 个来源';
            box.append(title);
            for(const mid of ids){
                const btn=document.createElement('button');
                btn.textContent=mid;
                btn.onclick=()=>{
                    const source=document.getElementById('source');
                    source.value=mid;
                    source.dispatchEvent(new Event('change'));
                    source.scrollIntoView({block:'center'});
                };
                box.append(btn);
            }
            content.append(box);
        }
    }
    document.getElementById('sourceGroups').replaceChildren(content);
    document.getElementById('tradeoffs').hidden=false;
}
function readyForPairing(mid) {
    const ix=pairingPlan.ids.indexOf(mid);
    const group=Object.keys(pairingPlan.prompts).indexOf(pairingTask);
    return ix>=0 && (pairingProgress[ix%2]?.done??0)>=8*Math.floor(ix/2)+2*(1+group);
}
for(const a of document.querySelectorAll('nav a')){
    a.addEventListener('click',()=>{
        const url=new URL(a.href);
        url.searchParams.set('mid', document.getElementById('source').value);
        a.href=url.href;
    });
}
window.forearmSchedule={root:pairingBase+pairingTask+'/',plan:pairingBase+'plan.json',methods:pairingMethods,
    metricColumns:pairingFields,refresh:refreshPairing,reviewReady:readyForPairing,
    onSample:data=>drawArmCurves(data && {motions:{gt:data.gt,...data.motions}}, {gt:'来源示范',...pairingMethods})};
