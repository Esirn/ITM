'use strict';
const query=new URLSearchParams(location.search);
const replication=query.get('run')==='patent-feedback';
const drawSeeds=['20261112','20261113','20261114'];
const selectedDraw=drawSeeds.includes(query.get('draw'))?query.get('draw'):drawSeeds[0];
const replicationRoot=selectedDraw===drawSeeds[0]?'/analysis-assets/patent-feedback-20261123-v1':'/analysis-assets/patent-head-draw-'+selectedDraw+'-20261126-v1';
const seeds=['20261012','20261013','20261014'];
const selectedSeed=seeds.includes(query.get('seed'))?query.get('seed'):seeds[0];
const root=replication?replicationRoot+'/'+selectedSeed:'/analysis-assets/paired-challenges-20261120-v1';
const inputs='/analysis-assets/observable-text-night-20261106-v1/inputs/';
const $=id=>document.getElementById(id);
const labels={transfer:'指定右臂迁移（双采样）',strong:'强基线',m1:'观测反馈',weaker_m1:'弱观测反馈',smooth:'平滑观测反馈',weak_text:'降低文本强度',m2:'旧文本协调',anchor:'仅修正起点',protected:'修正起点＋保护文本增量'};
const cols={head_acceleration_RMSE_m_s2:'头加速度 RMSE (m/s²)',jerk_absolute_m_s3:'全身 jerk (m/s³)',matching_score:'Matching',wrist_speed:'相对腕速 (m/s)',wrist_above_elbow:'腕高于肘比例',height_contact_horizontal_speed_proxy_m_s:'接触脚速 (m/s)',height_contact_coverage:'接触覆盖率'};
const edges=[[0,1],[1,4],[4,7],[7,10],[0,2],[2,5],[5,8],[8,11],[0,3],[3,6],[6,9],[9,12],[12,15],[9,13],[13,16],[16,18],[18,20],[9,14],[14,17],[17,19],[19,21]];
const geo=ITMReviewGeometry;
let extra,analysis,live,panels=[],frame=0,playing=false,revision=0,seen=-1;
async function read(url){const res=await fetch(url,{cache:'no-store'});if(!res.ok)throw Error(res.status+' '+url);return res.json();}
function makeTable(place,rows){
 const table=document.createElement('table');
 function line(values){const tr=table.insertRow();for(const value of values)tr.insertCell().textContent=value;}
 line(['方法','来源数',...Object.values(cols)]);
 const common={};
 if(replication && place==='summary'){
  for(const key of Object.keys(cols)){
   const valid=rows.map(([,items])=>new Set(items.filter(i=>Number.isFinite(i.metrics[key])).map(i=>i.mid)));
   common[key]=new Set([...(valid[0]||[])].filter(mid=>valid.every(ids=>ids.has(mid))));
  }
 }
 for(const [arm,items] of rows){
  line([labels[arm],items.length,...Object.keys(cols).map(key=>{
   const v=items.filter(i=>!common[key]||common[key].has(i.mid)).map(i=>i.metrics[key]).filter(Number.isFinite);
   if(!v.length)return '—';
   const value=(v.reduce((a,b)=>a+b,0)/v.length).toFixed(3);
   return replication&&v.length!==items.length?value+' (n='+v.length+')':value;
  })]);
 }
 $(place).replaceChildren(table);
}
async function show(){
 const token=++revision,group=$('group').value,task=live.tasks.find(t=>t.group===group&&t.motion_id===$('mid').value);
 renderHand(group);
 const useExtra=extra&&group!=='native';
 const arms=useExtra?[...live.arms[group],'transfer']:live.arms[group],rows=[...live.rows,...(extra?.rows||[])].filter(r=>r.group===group);
 const matched=live.tasks.filter(t=>t.group===group&&arms.every(a=>rows.some(r=>r.task_id===t.task_id&&r.arm===a)));
 makeTable('summary',arms.map(a=>[a,rows.filter(r=>r.arm===a&&matched.some(t=>t.task_id===r.task_id))]));
 const subset=rows.filter(r=>r.task_id===task.task_id);
 const all=await Promise.all([read(inputs+task.motion_id+'.json'),...subset.map(r=>read(root+'/'+r.arm+'/'+task.task_id+'.json'))]);
 if(token!==revision)return;
 panels=all.map((p,i)=>({...p,name:i?labels[subset[i-1].arm]:'原始示范'}));frame=0;playing=false;$('play').textContent='播放';
 $('caption').textContent=task.motion_id+' · '+task.caption;$('frame').max=panels[0].motion.length-1;
 $('panels').replaceChildren(...panels.map(p=>{const fig=document.createElement('figure'),cap=document.createElement('figcaption'),c=document.createElement('canvas');cap.textContent=p.name;c.width=220;c.height=235;fig.append(cap,c);p.canvas=c;return fig;}));
 makeTable('detail',subset.map(r=>[r.arm,[r]]));draw();
}
function draw(){
 if(!panels.length)return;
 const v=Number($('view').value),yaw=v===1?Math.PI/2:0,pitch=v===2?Math.PI/2:.12;
 const paths=panels.map(p=>p.sensor_positions.map(t=>geo.planar(t[4],yaw))),fit=geo.fit(paths.flat(),65,45,{minSpan:.1});
 panels.forEach((p,i)=>{const ctx=p.canvas.getContext('2d'),pose=p.motion[frame];ctx.clearRect(0,0,220,235);
 function pos(point){const xy=geo.project([point[0]-pose[0][0],point[1],point[2]-pose[0][2]],yaw,pitch);return [105+xy[0]*79,(v===2?130:224)-xy[1]*79];}
 ctx.lineWidth=2;ctx.strokeStyle='#265877';for(const [a,b] of edges){ctx.beginPath();ctx.moveTo(...pos(pose[a]));ctx.lineTo(...pos(pose[b]));ctx.stroke();}
 for(const [pt,color] of [[pose[21],'#bb3549'],[p.sensor_positions[frame][4],'#bf870e']]){ctx.fillStyle=color;ctx.beginPath();ctx.arc(...pos(pt),4,0,Math.PI*2);ctx.fill();}
 const dots=paths[i].map(q=>fit.point(q));ctx.beginPath();ctx.strokeStyle='#966400';dots.forEach(([x,y],j)=>j?ctx.lineTo(150+x,y+4):ctx.moveTo(150+x,y+4));ctx.stroke();ctx.fillRect(149+dots[frame][0],3+dots[frame][1],3,3);
 });
 const series=panels.map((p,i)=>i?{v:p.sensor_curves.head.predicted_acceleration.map(a=>Math.hypot(...a)),valid:p.sensor_curves.head.valid}:{v:p.acceleration.map(a=>Math.hypot(...a[4]))});
 const palette=['#141b24','#197dac','#ba5b0e','#777777','#984188','#148059','#db354c','#745e19'];
 const ctx=$('signal').getContext('2d');ctx.clearRect(0,0,900,190);const maximum=Math.max(.01,...series.flatMap(s=>s.v.filter((v,i)=>!s.valid||s.valid[i])));
 series.forEach((s,j)=>{ctx.strokeStyle=palette[j];ctx.beginPath();let start=true;s.v.forEach((a,i)=>{if(s.valid&&!s.valid[i]){start=true;return;}const x=38+840*i/(s.v.length-1),y=168-145*a/maximum;if(start)ctx.moveTo(x,y);else ctx.lineTo(x,y);start=false;});ctx.stroke();});
 ctx.fillStyle='#333';ctx.fillText(maximum.toFixed(2),1,24);ctx.fillText('0',10,170);ctx.fillRect(38+840*frame/(series[0].v.length-1),20,1,150);
 $('legend').replaceChildren(...panels.map((p,i)=>{const el=document.createElement('span');el.style.color=palette[i];el.textContent=(i?p.name:'输入')+'　';return el;}));
 $('frame').value=frame;
}
function choose(){const old=$('mid').value;const ids=live.tasks.filter(t=>t.group===$('group').value).map(t=>t.motion_id);$('mid').replaceChildren(...ids.map(id=>new Option(id,id)));if(ids.includes(old))$('mid').value=old;return show();}
function renderHand(group){
 const visible=analysis&&group!=='native';$('inspection').hidden=!visible;if(!visible)return;
 const t=document.createElement('table');
 for(const row of [['方法','来源','挥手子句 Matching ↓'],...analysis.summary.filter(r=>r.group===group).map(r=>[labels[r.arm],r.n,r.means.wave_clause_matching.toFixed(3)])]){
   const tr=t.insertRow();for(const v of row)tr.insertCell().textContent=v;
 }
 $('clause-table').replaceChildren(t);$('handplot').src=root+'/right-hand-'+group+'.png';
}
function initReplication(){
 document.title='头部平滑反馈复核';
 document.querySelector('header strong').textContent=document.title;
 document.querySelector('main h2').textContent='冻结权重的配对采样';
 $('group').replaceChildren(new Option('原文本 · 四种反馈设置','native'));
 const label=document.createElement('label'),select=document.createElement('select');
 label.textContent='训练种子 ';
 select.replaceChildren(...seeds.map(seed=>new Option(seed,seed)));select.value=selectedSeed;
 select.onchange=()=>{query.set('seed',select.value);location.search=query.toString();};
 label.append(select);$('group').closest('fieldset').prepend(label);
 const drawLabel=document.createElement('label'),drawSelect=document.createElement('select');
 drawLabel.textContent='采样种子 ';drawSelect.replaceChildren(...drawSeeds.map(d=>new Option(d,d)));drawSelect.value=selectedDraw;
 drawSelect.onchange=()=>{query.set('draw',drawSelect.value);location.search=query.toString();};
 drawLabel.append(drawSelect);label.after(drawLabel);
 delete cols.wrist_speed;delete cols.wrist_above_elbow;
 const report=document.createElement('section');report.id='replication-results';$('summary').after(report);
}
function duration(seconds){
 if(!Number.isFinite(seconds))return '测速中';
 return seconds<60?Math.ceil(seconds)+' 秒':Math.ceil(seconds/60)+' 分钟';
}
async function refreshReplication(){
 const progress=await read(replicationRoot+'/progress.json');
 const state={running:'运行中',completed:'已完成',failed:'失败'}[progress.status]||progress.status;
 const eta=progress.status==='running' && Number.isFinite(progress.eta_seconds)
  ?new Intl.DateTimeFormat('zh-CN',{timeZone:'Asia/Singapore',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hourCycle:'h23'}).format(new Date(Date.parse(progress.updated)+progress.eta_seconds*1000)):'';

 $('status').textContent=[state,progress.stage,'已核验 '+progress.finished+'/'+progress.total+' 个输出',
  'GPU 新采样 '+progress.generated+'/'+progress.planned_new,'复用 '+progress.reused,
  '全队列预计剩余 '+duration(progress.eta_seconds),eta?'预计 '+eta+'（UTC+8）结束':'',progress.eta_stage32_seconds!=null?'32 来源预计剩余 '+duration(progress.eta_stage32_seconds):'',
  '更新于 '+progress.updated,progress.error||''].filter(Boolean).join(' · ');
 const results=$('replication-results');
 if(selectedDraw===drawSeeds[0] && !document.getElementById('correction-result')){
  const r=await fetch(replicationRoot+'/matched_single_step_157.json',{cache:'no-store'});
  if(r.ok){
   const data=await r.json(), div=document.createElement('div');div.id='correction-result';
   const heading=document.createElement('h3');heading.textContent='单次修正 · 相同安装点误差下的修正位移 jerk';
   div.append(heading);const table=document.createElement('table');div.append(table);
   for(const values of [['权重','来源','触发','成功配平','jerk 降低','原修正 (m/s³)','平滑修正 (m/s³)'],...Object.entries(data.summary).map(([seed,x])=>{
    const v=x.all157;return [seed,v.total,v.triggered,v.matched,v.reduced,v.mean_base_jerk.toFixed(2),v.mean_smooth_jerk.toFixed(2)];
   })]){const row=table.insertRow();for(const value of values)row.insertCell().textContent=value;}
   results.append(div);
  }
 }
 if(progress.finished>=128 && !document.getElementById('stage32-result')){
  const r=await fetch(replicationRoot+'/stage32.json',{cache:'no-store'});
  if(r.ok){
   const data=await r.json(),div=document.createElement('div');div.id='stage32-result';
   const heading=document.createElement('h3');heading.textContent='完整生成 · 平滑反馈减去弱反馈（来源配对 95% 区间）';
   const table=document.createElement('table');div.append(heading,table);
   const format=v=>v.mean.toFixed(3)+' ['+v.ci95.map(n=>n.toFixed(3)).join(', ')+']';
   for(const values of [['来源','头加速度 RMSE (m/s²)','全身 jerk (m/s³)','Matching'],
    ...[['original8','原 8 条'],['additional24','新增 24 条'],['all32','全部 32 条']].map(([k,name])=>{
     const m=data[k].smooth_minus.weaker_m1;
     return [name,...['head_acceleration_RMSE_m_s2','jerk_absolute_m_s3','matching_score'].map(key=>format(m[key]))];})]){
    const row=table.insertRow();for(const value of values)row.insertCell().textContent=value;
   }
   results.append(div);
  }
 }
 if(progress.status==='completed' && !document.getElementById('full-result')){
  const a=document.createElement('a');a.id='full-result';a.href=replicationRoot+'/summary.json';a.textContent='157 来源三权重汇总';results.append(a);
 }
 if(progress.status==='completed' && !document.getElementById('nine-cell-result')){
  const url='/analysis-assets/patent-head-all-draws-20261126-v1/summary.json';
  const r=await fetch(url,{method:'HEAD',cache:'no-store'});
  if(r.ok){const a=document.createElement('a');a.id='nine-cell-result';a.href=url;a.textContent='三权重 × 三次采样联合结果';results.append(' · ',a);}
 }
 if(Number(selectedSeed)>progress.seed){$('caption').textContent='该权重正在队列中等待';return;}
 const res=await fetch(root+'/live.json',{cache:'no-store'});
 if(res.status===404)return;
 if(!res.ok)throw Error('读取样本失败 '+res.status);
 live=await res.json();
 if(!playing&&seen!==live.rows.length){seen=live.rows.length;await choose();}
}
if(replication)initReplication();
async function refresh(){live=await read(root+'/live.json');$('status').textContent=live.status+' · 已保存 '+live.rows.length+' / 80 个输出 · 训练种子 20261012，采样种子 20261112';if(live.status==='completed'&&!extra){const res=await fetch(root+'/transfer.json',{cache:'no-store'});if(res.ok){extra=await res.json();seen=-1;}}if(live.status==='completed'&&!analysis){const res=await fetch(root+'/analysis.json',{cache:'no-store'});if(res.ok){analysis=await res.json();renderHand($('group').value);}}if(!playing&&seen!==live.rows.length){seen=live.rows.length;await choose();}}
$('group').onchange=choose;$('mid').onchange=show;$('view').onchange=draw;$('frame').oninput=()=>{frame=Number($('frame').value);draw();};$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'暂停':'播放';};
setInterval(()=>{if(playing&&panels.length){frame=(frame+1)%panels[0].motion.length;draw();}},50);
function update(){(replication?refreshReplication():refresh()).catch(e=>$('status').textContent=e.message);}update();setInterval(update,12000);
