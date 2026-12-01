'use strict';
const params=new URLSearchParams(location.search);
const mode=params.get('mode');
const order=['side','raise'].includes(mode);
const original='/analysis-assets/arm-text-probe-20261201-v1/';
const probeBase=order?'/analysis-assets/arm-clause-order-20261201-v1/':original;
const opts={stand_a:'站立 · 表述 A',stand_b:'站立 · 表述 B',squat_a:'下蹲 · 表述 A',squat_b:'下蹲 · 表述 B'};
const requested=params.get('condition');
const condition=Object.hasOwn(opts,requested)?requested:'stand_a';
const arms=order?
    {alone:'只要求手臂动作',first:'手臂要求在前',last:'手臂要求在后'}:
    {free:'未指定手臂',side:'双臂静置两侧',raise:'双臂反复抬落'};
const titles={torso_wrist_speed:'相对腕速 (m/s)',wrist_height:'腕相对胸高 (m)',bilateral_range:'双侧升降幅度 (m)',
    bilateral_peaks:'双侧峰数',both_repeat:'双侧至少两峰 (0–1)',knee_p90_deg:'膝屈角 P90 (°)'};
const [,form]=condition.split('_');
const tag=condition+'_'+mode;
let probePlan,counts=[];

async function readProbe(root,path){
    const response=await fetch(root+path,{cache:'no-store'});
    if(!response.ok)throw Error('读取失败 '+path+' HTTP '+response.status);
    return response.json();
}
async function showPrompts(){
    probePlan=await readProbe(probeBase,'plan.json');
    let prompts;
    if(order){
        const parent=await readProbe(original,'plan.json');
        prompts={alone:probePlan.prompts['alone_'+form+'_'+mode],first:probePlan.prompts[tag],last:parent.prompts[tag]};
    }else{
        prompts=Object.fromEntries(Object.keys(arms).map(k=>[k,probePlan.prompts[condition+'_'+k]]));
    }
    for(const [key,label] of Object.entries(arms)){
        const li=document.createElement('li');
        li.textContent=label+' · '+prompts[key];
        document.getElementById('prompts').append(li);
    }
}
function statusLabel(card){
    if(card.error)return card.error;
    const states={waiting:'等待首轮结果',skipped:'无需启动',completed:'完成'};
    return states[card.status] || '预计剩余 '+Math.ceil(card.eta_seconds/60)+' 分钟';
}
async function refreshProbe(){
    if(!probePlan)await showPrompts();
    const cards=await Promise.all([0,1].map(g=>readProbe(probeBase,g+'/progress.json')));
    counts=cards.map(c=>c.done);
    document.getElementById('status').textContent=cards.map((c,i)=>
        'GPU '+i+' · '+c.done+'/'+c.total+' · '+statusLabel(c)).join('　');
    if(cards.every(c=>c.status==='skipped'))return true;
    if(!cards.every(c=>c.status==='completed'))return false;
    const response=await fetch(probeBase+'summary.json',{cache:'no-store'});
    if(!response.ok)return false;
    const summary=await response.json();
    let means;
    if(order){
        const parent=await readProbe(original,'summary.json');
        means={alone:summary.means['alone_'+form+'_'+mode],first:summary.means[tag],last:parent.means[tag]};
    }else{
        means=Object.fromEntries(Object.keys(arms).map(k=>[k,summary.means[condition+'_'+k]]));
    }
    document.getElementById('summary').replaceChildren(table(means));
    return true;
}
function reviewReady(mid){
    const ix=probePlan.ids.indexOf(mid);
    const group=order?(form==='b'?2:0)+(mode==='raise'?1:0):Object.keys(opts).indexOf(condition);
    return ix>=0 && counts[ix%2]>=12*Math.floor(ix/2)+3*(1+group);
}
if(order){
    document.querySelectorAll('footer a').forEach((a,i)=>{a.href=probeBase+'gpu'+i+'.log';});
    document.querySelector('main>p:not([id])').textContent='关闭 IMU，同一逐步噪声下只改英文提示。左侧来源动作只供参考。';
}
document.getElementById('title').textContent=opts[condition];
for(const a of document.querySelectorAll('nav a')){
    a.addEventListener('click',()=>{
        const url=new URL(a.href);
        url.searchParams.set('mid',document.getElementById('source').value);
        if(a.closest('#mode'))url.searchParams.set('condition',condition);
        else if(order)url.searchParams.set('mode',mode);
        a.href=url.href;
    });
}
window.forearmSchedule={root:probeBase+(order?tag:condition)+'/',plan:probeBase+'plan.json',methods:arms,metricColumns:titles,
    refresh:refreshProbe,onSample:data=>drawArmCurves(data,arms),reviewReady};
