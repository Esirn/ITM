'use strict';
const root='/analysis-assets/patent-forearm-leg-edits-20261128-v1',el=id=>document.getElementById(id);
const names={off:'关闭 IMU',paired:'双前臂 IMU，无反馈',combined:'双前臂 IMU，组合修正'};
const variants=['straight','squat','conflict'],titles=['直腿站立','下蹲','下蹲并保持双臂静止'];
const edges=[[0,1],[0,2],[0,3],[1,4],[4,7],[7,10],[2,5],[5,8],[8,11],[3,6],[6,9],[9,12],[12,15],[9,13],[13,16],[16,18],[18,20],[9,14],[14,17],[17,19],[19,21]];
let plan,sample,loaded='',request=0,playing=false,clips=[];
async function fetchData(url,optional=false){
 const r=await fetch(root+'/'+url,{cache:'no-store'});
 if(optional&&r.status===404)return null;
 if(!r.ok)throw Error('读取失败 '+r.status+' '+url);
 return r.json();
}
function table(rows){
 const t=document.createElement('table');
 rows.forEach(values=>{const row=t.insertRow();values.forEach(v=>row.insertCell().textContent=v);});return t;
}
function draw(){
 if(!clips.length)return;
 const frame=+el('frame').value,side=el('view').value==='side';
 el('time').value=(frame/20).toFixed(2)+' s';
 Array.from(el('poses').querySelectorAll('canvas')).forEach((canvas,k)=>{
  const ctx=canvas.getContext('2d'),p=clips[k][frame],origin=p[0];
  const xy=j=>[108+85*((p[j][0]-origin[0])*(side?0:.8)+(p[j][2]-origin[2])*(side?1:.6)),194-85*p[j][1]];
  ctx.clearRect(0,0,220,210);
  for(const [a,b] of edges){ctx.strokeStyle=[18,19,20,21].includes(b)?'#246694':[4,5,7,8].includes(b)?'#bb6238':'#556169';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(...xy(a));ctx.lineTo(...xy(b));ctx.stroke();}
 });
}
function render(){
 if(!sample)return;
 const m=el('method').value,outputs=sample.clips[m];clips=[sample.gt,...variants.map(v=>outputs[v].motion)];
 el('poses').replaceChildren(...['原示范（编辑前）',...titles].map((title,i)=>{
  const f=document.createElement('figure'),cap=document.createElement('figcaption'),c=document.createElement('canvas');c.width=220;c.height=210;
  cap.textContent=title;f.append(cap,c);if(i)f.title=plan.prompts[variants[i-1]].caption;return f;
 }));
 const fields=['knee_p90_deg','hip_height_p10_m','wrist_speed_m_s','left_rmse','right_rmse','squat_clause_matching'];
 el('metrics').replaceChildren(table([['文本','屈膝 P90 (°)','髋踝高度 P10 (m)','腕速 (m/s)','左前臂误差 (m/s²)','右前臂误差 (m/s²)','下蹲子句 Matching'],
 ...variants.map((v,i)=>[titles[i],...fields.map(k=>outputs[v].metrics[k].toFixed(3))])]));
 el('frame').max=sample.gt.length-1;draw();
}
function estimates(r,title){
 const rows=[['方法','下蹲减直腿 · 屈膝度数','加双臂静止条款 · 屈膝度数','加条款 · 右前臂误差 (m/s²)']];
 const fmt=d=>d.mean.toFixed(2)+' ['+d.ci95.map(x=>x.toFixed(2)).join(', ')+']';
 for(const m of plan.methods){
  rows.push([names[m],fmt(r.squat_minus_straight[m].knee_p90_deg),fmt(r.conflict_minus_squat[m].knee_p90_deg),fmt(r.conflict_minus_squat[m].right_rmse)]);
 }
 const h=document.createElement('h4');h.textContent=title+' · 均值与 95% 配对区间';el('reports').append(h,table(rows));
}
async function refresh(){
 const seq=++request,j=el('job').value,id=el('source').value,key=j+'/'+id;
 const states=await Promise.all([0,1].map(i=>fetchData(i+'/progress.json')));
 if(seq!==request)return;
 el('queues').replaceChildren(...states.map((s,i)=>{
  const d=document.createElement('div'),b=document.createElement('progress'),a=document.createElement('a');
  b.max=s.planned_new;b.value=s.generated;a.href=root+'/'+i+'/run.log';a.textContent='日志';
  const eta=Number.isFinite(s.eta_seconds)?new Date(Date.parse(s.updated)+s.eta_seconds*1000).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit',timeZone:'Asia/Singapore'}):'测速中';
  d.append('GPU '+i+' ',b,' '+s.generated+'/'+s.planned_new+' · '+(s.error|| (s.status==='completed'?'已完成':'预计 '+eta+' 完成'))+' ',a);return d;
 }));
 if(loaded!==key){
  const data=await fetchData(j+'/review/'+id+'.json',true);if(seq!==request)return;
  sample=data;playing=false;el('play').textContent='播放';el('frame').value=0;
  el('caption').textContent=data?id+' · 原始描述：'+data.original_caption:id+' · 等待本来源的九个输出';
  if(data){loaded=key;render();}else{loaded='';clips=[];el('poses').replaceChildren();el('metrics').replaceChildren();}
 }
 const [one,full]=await Promise.all([fetchData(j+'/summary.json',true),fetchData('summary.json',true)]);
 if(seq!==request)return;el('reports').replaceChildren();
 if(one)estimates(one,j);if(full)estimates(full.all32,'三份权重 × 三次采样');
 if(!one&&!full)el('reports').textContent='该组合的 32 个来源齐全后发布。';
}
function update(){refresh().catch(e=>el('error').textContent=e.message);}
(async()=>{
 plan=await fetchData('plan.json');
 plan.jobs.forEach(j=>el('job').add(new Option(j.training_seed+' / '+j.sampling_seed,j.id)));
 plan.ids.forEach(i=>el('source').add(new Option(i,i)));plan.methods.forEach(m=>el('method').add(new Option(names[m],m)));
 const mid=new URLSearchParams(location.search).get('mid');if(plan.ids.includes(mid))el('source').value=mid;
 el('method').value='combined';el('job').onchange=el('source').onchange=update;el('method').onchange=render;el('view').onchange=el('frame').oninput=draw;
 el('play').onclick=()=>{playing=!playing;el('play').textContent=playing?'暂停':'播放';};
 await refresh();setInterval(update,15000);setInterval(()=>{if(playing&&clips.length){el('frame').value=(+el('frame').value+1)%clips[0].length;draw();}},50);
})().catch(e=>el('error').textContent=e.message);
