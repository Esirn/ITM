'use strict';
const studyRoot='/analysis-assets/arm-priority-20261201-v1/';
const urlParams=new URLSearchParams(location.search);
const prioritySeed=urlParams.get('seed')==='20261114'?'20261114':'20261113';
const gpuIndex=prioritySeed==='20261114'?1:0;
const captions={repeat:'反复抬落',once:'抬落一次',up:'双手举过头',down:'双臂垂于两侧'};
const taskKey=Object.hasOwn(captions,urlParams.get('task'))?urlParams.get('task'):'base';
const baseView=taskKey==='base';
const policyNames={text:'文本优先 · 0.25',fixed:'固定半强度 · 0.5',demo:'示范优先 · 1'};
const names=baseView?captions:policyNames;
const metricsLabels={bilateral_peaks:'双侧峰数',both_repeat:'双腕重复 (0–1)',both_once:'双腕各一次 (0–1)',
    overhead_fraction:'头上帧占比',mean_side_rmse:'左右 RMSE (m/s²)',jerk:'jerk (m/s³)',knee_p90_deg:'膝屈角 P90 (°)'};
let priorityPlan,progressCards=[],gates,shownSources=0;
let selectedPrioritySource=null,pairVersion=0,pairShown=false;
const ui=id=>document.getElementById(id);
function navUrl(task,seed,mid){
    const url=new URL(location.href);url.searchParams.set('task',task);url.searchParams.set('seed',seed);
    if(mid)url.searchParams.set('mid',mid);
    return url.href;
}
for(const [key,label] of Object.entries({base:'纯文本正对照',...captions})){
    const a=document.createElement('a');a.href=navUrl(key,prioritySeed,urlParams.get('mid'));a.textContent=label;
    a.onclick=()=>{a.href=navUrl(key,prioritySeed,ui('source').value);};ui('views').append(a);
}
ui('seed').value=prioritySeed;
ui('seed').onchange=()=>{location.href=navUrl(taskKey,ui('seed').value,ui('source').value);};
ui('explain').textContent=baseView?'左栏是提供时长和逐步噪声身份的来源动作，右侧四栏只输入英文文本。':'左栏是双前臂示范；其余三栏共享输入和噪声，只改变去噪时的 IMU 系数。文本引导均为 2.5。';
async function readStudy(path){
    const r=await fetch(studyRoot+path,{cache:'no-store'});
    if(!r.ok)throw Error('读取 '+path+' 失败 ('+r.status+')');
    return r.json();
}
function readyPriority(mid){
    const sourceIndex=priorityPlan.ids.indexOf(mid),card=progressCards[gpuIndex];
    if(sourceIndex<0 || !card)return false;
    if(baseView)return card.done>=4*(sourceIndex+1);
    const eligible=['count','height'].filter(f=>gates?.[f].passed).flatMap(f=>priorityPlan.families[f].slice(0,2));
    const i=eligible.indexOf(taskKey);
    return i>=0 && card.done>=128+3*(sourceIndex*eligible.length+i+1);
}
async function showSourcePair(){
    const mid=selectedPrioritySource;
    if(baseView || !mid || pairShown || !gates)return;
    const ix=priorityPlan.ids.indexOf(mid);
    const perSource=6*Object.values(gates).filter(g=>g.passed).length;
    const current=progressCards[gpuIndex];
    if(ix<0 || current.done<128+perSource*(ix+1)+(current.status==='completed'?0:1))return;
    const family=['once','repeat'].includes(taskKey)?'count':'height';
    const [a,b,field]=priorityPlan.families[family],scale=family==='height'?100:1;
    const version=++pairVersion;
    const [base,paired]=await Promise.all(['base','priority'].map(phase=>
        readStudy(prioritySeed+'/records/'+phase+'/'+mid+'.json')));
    if(version!==pairVersion || !selectedPrioritySource || mid!==selectedPrioritySource)return;
    const grid=document.createElement('table'),head=grid.createTHead().insertRow();
    for(const text of ['行为或误差','纯文本',...Object.values(policyNames)]){
        const th=document.createElement('th');th.textContent=text;head.append(th);
    }
    const unit=family==='count'?' · 腕峰数':' · 过头帧 %';
    const body=grid.createTBody();
    for(const [label,get] of [[captions[a]+unit,(x,y)=>scale*x[field]],
        [captions[b]+unit,(x,y)=>scale*y[field]],
        ['正向减对照'+(family==='count'?' (个峰)':' (百分点)'),(x,y)=>scale*(x[field]-y[field])],
        ['两句的平均佩戴点误差 (m/s²)',(x,y)=>(x.mean_side_rmse+y.mean_side_rmse)/2]]){
        const tr=body.insertRow();tr.insertCell().textContent=label;
        tr.insertCell().textContent=get(base.metrics[a],base.metrics[b]).toFixed(2);
        for(const m of Object.keys(policyNames)){
            tr.insertCell().textContent=get(paired.metrics[a][m],paired.metrics[b][m]).toFixed(2);
        }
    }
    ui('pairedTable').replaceChildren(grid);ui('pairedSection').hidden=false;pairShown=true;
}
function showPrioritySample(data){
    drawArmCurves(data && {motions:{gt:data.gt,...data.motions}},{gt:'来源示范',...names});
    selectedPrioritySource=data?.mid ?? null;
    pairVersion++;pairShown=false;ui('pairedSection').hidden=true;
    showSourcePair().catch(error=>{ui('status').textContent=error.message;});
}
function fmtInterval(value,scale=1) {
    return (value.mean*scale).toFixed(2)+' ['+value.ci95.map(x=>(x*scale).toFixed(2)).join(', ')+']';
}
function renderGate(){
    ui('checks').replaceChildren();
    for(const [f,key,unit] of [['count','反复减一次的腕峰数','个'],['height','过头减垂臂的头上帧占比','百分点']]){
        const p=document.createElement('p'),g=gates[f];
        p.textContent=key+' · '+fmtInterval(g.difference,f==='height'?100:1)+' '+unit+' · '+(g.passed?'进入优先级实验':'此项结束于纯文本对照');
        ui('checks').append(p);
    }
}
async function showCompletedSources(){
    const eligible=gates?Object.keys(gates).filter(f=>gates[f].passed).length:0;
    const perSource=baseView?4:6*eligible;
    if(!perSource)return;
    const available=Math.min(...progressCards.map(c=>{
        if(baseView && (c.phase==='priority'||['waiting','completed'].includes(c.status)))return 32;
        const n=c.done-(baseView?0:128);
        return Math.max(0,Math.floor((n-1)/perSource));
    }));
    const count=Math.min(32,8*Math.floor(available/8));
    if(count<=shownSources)return;
    const phase=baseView?'base':'priority';
    const rows=await Promise.all(priorityPlan.jobs.flatMap(j=>priorityPlan.ids.slice(0,count).map(mid=>
        readStudy(j.sampling_seed+'/records/'+phase+'/'+mid+'.json'))));
    const means={};
    for(const key of Object.keys(names)){
        means[key]={};
        for(const field of Object.keys(metricsLabels)){
            means[key][field]=rows.reduce((sum,r)=>sum+(baseView?r.metrics[key]:r.metrics[taskKey][key])[field],0)/rows.length;
        }
    }
    ui('summary').replaceChildren(table(means));
    ui('summaryTitle').textContent='前 '+count+' / 32 个共同来源 · 两次采样的均值';
    shownSources=count;
}
async function refreshPriority(){
    if(!priorityPlan)priorityPlan=await readStudy('plan.json');
    progressCards=await Promise.all([0,1].map(i=>readStudy(i+'/progress.json')));
    ui('status').textContent=progressCards.map((c,i)=>{
        const phase=c.phase==='base'?'纯文本阶段':'优先级阶段';
        const status=c.error || ({loading:'加载中',waiting:'等待两组种子汇总',completed:'完成'}[c.status] || '本阶段剩余约 '+Math.ceil(c.eta_seconds/60)+' 分钟');
        return 'GPU '+i+' · '+phase+' · '+c.done+'/'+c.total+' · '+status;
    }).join('　');
    const finished=progressCards.every(c=>c.status==='completed');
    if(!gates && (finished || progressCards.some(c=>c.phase==='priority'))){
        gates=await readStudy('gate.json');renderGate();
    }
    const family=['repeat','once'].includes(taskKey)?'count':'height';
    if(!baseView && gates && !gates[family].passed){
        ui('explain').textContent='此任务的纯文本判据未通过，因此没有三档优先级采样。请切换至纯文本正对照查看动作。';return true;
    }
    if(!baseView)await showSourcePair();
    if(!finished){
        await showCompletedSources();return false;
    }
    ui('summaryTitle').textContent='全部 32 个来源 · 两次采样的均值';
    const report=await readStudy('summary.json');
    ui('summary').replaceChildren(table(baseView?report.base:report.cells[taskKey]));
    if(!baseView){
        const e=report.effects[family],p=document.createElement('p'),q=document.createElement('p');
        p.textContent='文本优先：两种指令的可区分程度变化 '+fmtInterval(e.text_separation_text_minus_fixed,family==='height'?100:1)+(family==='height'?' 个百分点':' 个峰');
        q.textContent='示范优先：两种指令的平均佩戴点 RMSE 变化 '+fmtInterval(e.rmse_demo_minus_fixed)+' m/s²';
        ui('effects').replaceChildren(p,q);ui('effectSection').hidden=false;
    }
    return true;
}
window.forearmSchedule={root:studyRoot+prioritySeed+'/'+taskKey+'/',plan:studyRoot+'plan.json',methods:names,
    metricColumns:metricsLabels,refresh:refreshPriority,reviewReady:readyPriority,
    onSample:showPrioritySample};
