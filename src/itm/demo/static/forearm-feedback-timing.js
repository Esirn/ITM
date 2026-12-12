'use strict';
const schedule = window.forearmSchedule;
const root = schedule ? schedule.root : '/analysis-assets/patent-forearm-feedback-timing-20261129-v1/';
const byId = id => document.getElementById(id);
const methods = schedule ? schedule.methods : {paired:'无反馈',post1:'生成后修正 1 次',post7:'生成后修正 7 次',during7:'采样中修正 7 次'};
const clockStudy = schedule?.clock === true;
const fields = clockStudy ? ['affected_rmse','other_rmse','received_time_rmse','relative_accel_rmse','jerk','matching'] : ['left_rmse','right_rmse','relative_accel_rmse','jerk','matching'];
const sensorLabels = clockStudy ? ['延迟侧 · 原时钟','另一侧 · 原时钟','延迟侧 · 收到的时钟'] : ['左侧 RMSE (m/s²)','右侧 RMSE (m/s²)'];
if (schedule) fields.push('contact_coverage','contact_speed_m_s');
if (schedule?.knee) fields.push('knee_p90_deg');
const tableFields=schedule?.metricColumns ? Object.keys(schedule.metricColumns) : fields;
const chains = [[0,1,4,7,10],[0,2,5,8,11],[0,3,6,9,12,15],[9,13,16,18,20],[9,14,17,19,21]];
let sample, panels = [], playing = false, layout, version = 0;
async function load(path, optional=false) {
    const response = await fetch(root + path, {cache:'no-store'});
    if (optional && response.status===404) return null;
    if (!response.ok) throw new Error(path + ' HTTP ' + response.status);
    return response.json();
}
function table(values) {
    const table = document.createElement('table');
    const header = table.createTHead().insertRow();
    const labels=schedule?.metricColumns ? Object.values(schedule.metricColumns) : [...sensorLabels,'左右差 RMSE (m/s²)','全身 jerk (m/s³)','Matching',...(schedule?['近地覆盖率','近地脚速 (m/s)']:[]),...(schedule?.knee?['膝屈角 P90 (°)']:[])];
    for (const text of ['方法',...labels]) {
        const th = document.createElement('th'); th.textContent = text; header.append(th);
    }
    const body = table.createTBody();
    for (const [key,title] of Object.entries(methods)) {
        const row = body.insertRow();
        for (const value of [title,...tableFields.map(f=>values[key][f]==null?'无近地帧':values[key][f].toFixed(3))]) row.insertCell().textContent = value;
    }
    return table;
}
function project(point) { return ITMReviewGeometry.project(point, Number(byId('camera').value), 0.09); }
function fit() {
    if (!sample) return;
    const points = panels.flatMap(p => p.motion.flatMap(frame => frame.map(project)));
    layout = ITMReviewGeometry.fit(points,220,200,{padding:10});
    draw();
}
function draw() {
    const index = Number(byId('frame').value);
    const colors = schedule?.segmentColors ?? (schedule?.head ? {15:'#bc5c27'} : {20:'#bc5c27',21:'#137984'});
    byId('time').value = (index/20).toFixed(2) + ' s';
    for (const {canvas,motion} of panels) {
        const ctx = canvas.getContext('2d'), pose = motion[index].map(j=>layout.point(project(j)));
        ctx.clearRect(0,0,220,200);
        for (const chain of chains) {
            for (let k=1;k<chain.length;k++) {
                const j=chain[k];
                ctx.strokeStyle = colors[j] ?? '#475866';
                ctx.lineWidth = 2;
                ctx.beginPath();ctx.moveTo(...pose[chain[k-1]]);ctx.lineTo(...pose[j]);ctx.stroke();
            }
        }
    }
}
async function select() {
    const token = ++version, mid = byId('source').value;
    playing=false;byId('play').textContent='播放';
    if (schedule?.reviewReady && !schedule.reviewReady(mid)) {
        schedule.onSample?.(null);
        byId('caption').textContent=mid+' · 等待该来源的对照生成';sample=null;panels=[];byId('panels').replaceChildren();byId('metrics').replaceChildren();return;
    }
    const data=await load('review/'+mid+'.json',Boolean(schedule));
    if (token!==version) return;
    sample=data;
    schedule?.onSample?.(data);
    if (!sample) {
        panels=[];byId('caption').textContent=mid+' · 等待该来源的对照生成';
        byId('panels').replaceChildren();byId('metrics').replaceChildren();return;
    }
    byId('caption').textContent=mid+' · '+sample.caption;
    byId('metrics').replaceChildren(table(sample.metrics));
    const figures=[];
    panels=Object.entries({gt:schedule?.knee?'编辑前的原始示范':'原始示范',...methods}).map(([key,label])=>{
        const fig=document.createElement('figure'),caption=document.createElement('figcaption'),canvas=document.createElement('canvas');
        caption.textContent=label;canvas.width=220;canvas.height=200;fig.append(caption,canvas);figures.push(fig);
        return {canvas,motion:key==='gt'?sample.gt:sample.motions[key]};
    });
    byId('panels').replaceChildren(...figures);byId('frame').max=sample.gt.length-1;byId('frame').value=0;fit();
}
async function start() {
    const [plan,progress]=await Promise.all([load('plan.json'),load('progress.json')]);
    byId('status').textContent=progress.done+'/'+progress.total+' 个配对组合已完成';
    if (progress.done===progress.total) {
        const report=await load('summary.json');byId('summary').replaceChildren(table(report.all157.means));
    }
    plan.review_ids.forEach(id=>byId('source').add(new Option(id,id)));
    const mid=new URLSearchParams(location.search).get('mid');
    if (plan.review_ids.includes(mid)) byId('source').value=mid;
    await select();
}
function fail(error) { byId('status').textContent=error.message; }
byId('source').onchange=()=>select().catch(fail);
byId('camera').onchange=fit;byId('frame').oninput=draw;
byId('play').onclick=()=>{if(sample){playing=!playing;byId('play').textContent=playing?'暂停':'播放';}};
setInterval(()=>{if(playing){byId('frame').value=(Number(byId('frame').value)+1)%sample.gt.length;draw();}},50);
async function refreshStudy() {
    const gpus=clockStudy?[schedule.gpu]:[0,1];
    const response=await Promise.all(gpus.map(async gpu=>{
        const r=await fetch(root+(clockStudy?'':gpu+'/')+'progress.json',{cache:'no-store'});
        if (r.status===404) return null;
        if (!r.ok) throw new Error('无法读取 GPU '+gpu+' 的进度');
        return r.json();
    }));
    byId('status').textContent=response.map((s,i)=>s?
        'GPU '+gpus[i]+' · '+s.done+'/'+s.total+' · 本阶段剩余约 '+Math.ceil(s.eta_seconds/60)+' 分钟':
        'GPU '+gpus[i]+' · 等待启动').join('　');
    if (response.every(s=>s && s.done===s.total)) {
        const r=await fetch(root+'summary.json',{cache:'no-store'});
        if (r.ok) {
            const report=await r.json();
            for (const method of Object.keys(methods)) {
                for (const k of ['contact_coverage','contact_speed_m_s']) {
                    report.means[method][k]=report.geometry[k].means?.[method];
                }
            }
            byId('summary').replaceChildren(table(report.means));
            if (report.generation) {
                const t=document.createElement('table');
                const header=t.createTHead().insertRow();
                for (const label of [schedule.populationLabel || '512 来源 · 九组均值','FID','Matching','R@1']) {
                    const th=document.createElement('th');th.textContent=label;header.append(th);
                }
                const body=t.createTBody();
                for (const [key,label] of Object.entries(methods)) {
                    const row=body.insertRow(),g=report.generation[key];
                    for (const v of [label,g.FID.toFixed(4),g.Matching.toFixed(4),g.R1.toFixed(4)]) row.insertCell().textContent=v;
                }
                byId('generation').replaceChildren(t);
            }
            byId('denominator').textContent='近地脚速取各方法在全部权重和噪声下均有近地帧的 '+report.geometry.contact_speed_m_s.n+' 个来源。';
            byId('status').textContent='已完成 · '+report.n+' 个来源 · '+(schedule.drawLabel || report.weight_draw_cells+' 组权重与噪声');
            return true;
        }
    }
    return false;
}
async function startStudy() {
    const r=await fetch(schedule.plan,{cache:'no-store'});
    if (!r.ok) throw new Error('无法读取实验计划');
    const plan=await r.json();
    const ids=schedule.idsKey ? plan[schedule.idsKey] : plan.review_ids ?? plan.ids;
    ids.forEach(id=>byId('source').add(new Option(id,id)));
    const mid=new URLSearchParams(location.search).get('mid');
    if (ids.includes(mid)) byId('source').value=mid;
    async function tick() {
        try {
            const complete=await (schedule.refresh ? schedule.refresh() : refreshStudy());
            if (!sample) await select();
            if (!complete) setTimeout(tick,8000);
        } catch(error) { fail(error); }
    }
    await tick();
}
(schedule ? startStudy() : start()).catch(fail);
