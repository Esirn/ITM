'use strict';
const root = '/analysis-assets/patent-forearm-feedback-timing-20261129-v1/';
const byId = id => document.getElementById(id);
const methods = {paired:'无反馈',post1:'生成后修正 1 次',post7:'生成后修正 7 次',during7:'采样中修正 7 次'};
const fields = ['left_rmse','right_rmse','relative_accel_rmse','jerk','matching'];
const chains = [[0,1,4,7,10],[0,2,5,8,11],[0,3,6,9,12,15],[9,13,16,18,20],[9,14,17,19,21]];
let sample, panels = [], playing = false, layout, version = 0;
async function load(path) {
    const response = await fetch(root + path, {cache:'no-store'});
    if (!response.ok) throw new Error(path + ' HTTP ' + response.status);
    return response.json();
}
function table(values) {
    const table = document.createElement('table');
    const header = table.createTHead().insertRow();
    for (const text of ['方法','左侧 RMSE (m/s²)','右侧 RMSE (m/s²)','左右差 RMSE (m/s²)','全身 jerk (m/s³)','Matching']) {
        const th = document.createElement('th'); th.textContent = text; header.append(th);
    }
    const body = table.createTBody();
    for (const [key,title] of Object.entries(methods)) {
        const row = body.insertRow();
        for (const value of [title,...fields.map(f=>values[key][f].toFixed(3))]) row.insertCell().textContent = value;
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
    byId('time').value = (index/20).toFixed(2) + ' s';
    for (const {canvas,motion} of panels) {
        const ctx = canvas.getContext('2d'), pose = motion[index].map(j=>layout.point(project(j)));
        ctx.clearRect(0,0,220,200);
        for (const chain of chains) {
            for (let k=1;k<chain.length;k++) {
                const j=chain[k];
                ctx.strokeStyle = j===20?'#bc5c27':j===21?'#137984':'#475866';ctx.lineWidth=2;
                ctx.beginPath();ctx.moveTo(...pose[chain[k-1]]);ctx.lineTo(...pose[j]);ctx.stroke();
            }
        }
    }
}
async function select() {
    const token = ++version, mid = byId('source').value;
    playing=false;byId('play').textContent='播放';
    const data=await load('review/'+mid+'.json');
    if (token!==version) return;
    sample=data;byId('caption').textContent=mid+' · '+sample.caption;
    byId('metrics').replaceChildren(table(sample.metrics));
    const figures=[];
    panels=Object.entries({gt:'原始示范',...methods}).map(([key,label])=>{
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
start().catch(fail);
