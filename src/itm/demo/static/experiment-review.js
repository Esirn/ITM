'use strict';
const $=id=>document.getElementById(id), esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const state={step:null,case:null,frame:0,playing:false,last:0,yaw:-.7,pitch:.12,token:0,layout:null};
const geometry=ITMReviewGeometry;
const chains=[[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]];
const colors=['#70818c','#146f90','#dc8040','#7a56a8','#28885e'];
const columns=[['头部位置 m','observed_relative_position_mean_m'],['头部速度 m/s','observed_relative_velocity_RMSE_m_s'],['全身相对 m','root_relative_MPJPE_m'],['全身 global m','global_MPJPE_m'],['根轨迹 m','root_path_RMSE_m'],['头部 jerk m/s³','observed_relative_jerk_mean_m_s3'],['全身 jerk m/s³','jerk_absolute_m_s3']];
const fmt=(value,digits=4)=>value==null?'未计算':Number(value).toFixed(digits);
async function json(url){const response=await fetch(url);if(!response.ok)throw new Error(`加载失败 ${response.status}`);return response.json();}
function table(rows,headers){return `<table><thead><tr>${headers.map(s=>`<th>${esc(s)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;}
function aggregate(){
 const rows=state.step.aggregates.map(r=>[r.label,...columns.map(([,key])=>fmt(r.metrics[key])),fmt(r.semantic.matching_score),...r.semantic.r_precision.map(v=>fmt(v,5)),fmt(r.semantic.fid),fmt(r.semantic.diversity)]);
 $('aggregate').innerHTML=table(rows,['方法 · n=32',...columns.map(c=>c[0]),'Matching ↓','R@1 ↑','R@2 ↑','R@3 ↑','FID ↓（开发）','Diversity']);
 const keys=['GT_contact_coverage','GT_contact_horizontal_speed_proxy_m_s','floor_penetration_mean_proxy_m','floor_penetration_max_proxy_m','foot_below_floor_5mm_fraction_proxy'];
 $('quality').innerHTML=table(state.step.aggregates.map(r=>[r.label,...keys.map(k=>`${fmt(r.quality_proxies[k]?.mean)} / n=${r.quality_proxies[k]?.valid_n??0}`)]),['方法','GT接触覆盖率','GT接触时水平足速 m/s','平均地面穿透 m','各片段最深穿透的均值 m','足部低于地面5mm比例']);
}
function cases(){const query=$('search').value.toLowerCase();const rows=state.step.cases.filter(r=>`${r.motion_id} ${r.caption}`.toLowerCase().includes(query));const previous=$('case').value;$('case').innerHTML=rows.map(r=>`<option value="${esc(r.motion_id)}">${esc(r.motion_id)} · ${esc(r.caption)}</option>`).join('');if(rows.some(r=>r.motion_id===previous))$('case').value=previous;return rows;}
async function loadStep(){
 const token=++state.token;state.playing=false;const step=await json(`/analysis-assets/${encodeURIComponent($('step').value)}/step.json`);if(token!==state.token)return;
 state.step=step;$('title').textContent=step.title;$('scope').textContent=`${step.sources} 个完整验证来源 · ${step.methods} 个对照方法 · 单训练状态／K=1 · 逐来源等权平均`;$('notes').innerHTML=step.notes.map(v=>`<li>${esc(v.replace('根轨迹使用共同世界坐标','头部水平轨迹使用共同世界坐标'))}</li>`).join('');
 $('csv').href=`/analysis-assets/${step.id}/per_source.csv`;$('csv').download='';$('json').href=`/analysis-assets/${step.id}/aggregates.json`;$('json').download='';aggregate();cases();await loadCase();
}
async function loadCase(){
 const id=$('case').value;if(!id){$('status').textContent='没有匹配来源';return;}
 const token=++state.token;state.playing=false;$('play').textContent='▶ 播放';
 const motion=await json(`/analysis-assets/${state.step.id}/${id}.json`);if(token!==state.token)return;
 state.case=motion;state.frame=0;state.layout=null;$('frame').max=motion.frames-1;$('caption').textContent=`${id} · ${motion.caption}`;$('source').textContent=`${motion.source_group_id} · ${motion.frames} 帧 · ${(motion.frames/motion.fps).toFixed(2)} 秒`;
 $('snapshot').src=`/analysis-assets/${state.step.id}/snapshots/${id}.svg`;
 $('motions').innerHTML=motion.panels.map((p,i)=>`<article class="motion"><h3 style="color:${colors[i%colors.length]}">${esc(p.label)}</h3><canvas id="motion-${i}" width="300" height="280"></canvas><p>${p.metrics?`头部位置 ${fmt(p.metrics.observed_relative_position_mean_m)} m · 速度 ${fmt(p.metrics.observed_relative_velocity_RMSE_m_s)} m/s<br>Matching ${fmt(p.semantic.matching_score)} · 检索名次 ${p.semantic.matched_motion_rank}/32`:'参考动作；不作为生成方法排名'}</p></article>`).join('');
 $('per-case').innerHTML=table(motion.panels.filter(p=>p.metrics).map(p=>[p.label,...columns.map(([,key])=>fmt(p.metrics[key])),fmt(p.semantic.matching_score),`${p.semantic.matched_motion_rank}/32`]),['方法',...columns.map(c=>c[0]),'配对 Matching ↓','检索名次 ↓']);
 motion.panels.forEach((p,i)=>{let last=null;const canvas=$(`motion-${i}`);canvas.onpointerdown=e=>{last=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};canvas.onpointermove=e=>{if(!last)return;state.yaw+=(e.clientX-last[0])*.01;state.pitch=Math.max(-.6,Math.min(Math.PI/2,state.pitch+(e.clientY-last[1])*.005));last=[e.clientX,e.clientY];draw();};canvas.onpointerup=()=>last=null;canvas.onpointercancel=()=>last=null;});
 try{$('review-note').value=JSON.parse(localStorage.getItem('itm-experiment-notes')||'{}')[`${state.step.id}/${id}`]||'';}catch{$('review-note').value='';}
 const url=new URL(location.href);url.searchParams.set('step',state.step.id);url.searchParams.set('case',id);history.replaceState(null,'',url);
 draw();$('status').textContent=`已加载 ${motion.panels.length} 组同步动作 · 全部32来源可选`;document.body.dataset.ready='true';
 $('drift-diagnosis').hidden=id!=='001539';
 if(id==='001539'){
  const diagnostic=await json('/analysis-assets/diagnostics/head_drift_001539_20261014_v1/report.json');if(token!==state.token)return;
  $('drift-summary').textContent=diagnostic.frontend_explanation;
  $('drift-table').innerHTML=table(diagnostic.motion_metrics.map(r=>[r.label,fmt(r.head_horizontal_path_m),fmt(r.head_horizontal_net_displacement_m),fmt(r.root_horizontal_path_m),fmt(r.head_world_position_mean_error_m)]),['方法','头部水平路径 m','头部水平净位移 m','骨盆水平路径 m','头部世界位置误差 m']);
  $('drift-json').href='/analysis-assets/diagnostics/head_drift_001539_20261014_v1/report.json';
 }
}
function layout(){
 const c=state.case,world=$('world-position').checked,key=`${state.yaw}|${state.pitch}|${world}`;
 if(state.layout?.key===key)return state.layout;
 const points=c.panels.flatMap(p=>p.motion.flatMap(pose=>pose.map(v=>geometry.project(world?v:[v[0]-pose[0][0],v[1],v[2]-pose[0][2]],state.yaw,state.pitch))));
 const paths=geometry.headPaths(c.panels,state.yaw);
 return state.layout={key,world,paths,body:geometry.fit(points,300,180,{padding:14,maxScale:106}),inset:geometry.fit(paths.flat(),80,52,{padding:4,minSpan:.5}),large:geometry.fit(paths.flat(),770,220,{padding:15,minSpan:.1})};
}
function axes(ctx,x,y,length){
 ctx.strokeStyle='#526675';ctx.fillStyle='#526675';ctx.lineWidth=1;ctx.font='9px system-ui';
 for(const [axis,label] of [[[1,0,0],'+X'],[[0,0,1],'+Z']]){const vector=geometry.planar(axis,state.yaw);ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+vector[0]*length,y-vector[1]*length);ctx.stroke();ctx.fillText(label,x+vector[0]*(length+4)-5,y-vector[1]*(length+4));}
}
function draw(){
 const c=state.case;if(!c)return;$('frame').value=state.frame;$('time').textContent=`${c.timestamps[state.frame].toFixed(2)} s`;
 const fit=layout();
 c.panels.forEach((p,i)=>{const ctx=$(`motion-${i}`).getContext('2d');ctx.clearRect(0,0,300,280);ctx.strokeStyle='#c0cbd3';if(state.pitch<.65){const floor=100+fit.body.point([0,0])[1];ctx.beginPath();ctx.moveTo(15,floor);ctx.lineTo(285,floor);ctx.stroke();}
  const pose=p.motion[state.frame],root=pose[0];const project=v=>{const q=fit.body.point(geometry.project(fit.world?v:[v[0]-root[0],v[1],v[2]-root[2]],state.yaw,state.pitch));return [q[0],100+q[1]];};
  ctx.strokeStyle=colors[i%colors.length];ctx.lineWidth=2.5;for(const chain of chains){ctx.beginPath();chain.forEach((id,j)=>{const q=project(pose[id]);j?ctx.lineTo(...q):ctx.moveTo(...q);});ctx.stroke();}const head=project(pose[15]);ctx.fillStyle='#e5962c';ctx.beginPath();ctx.arc(...head,4,0,Math.PI*2);ctx.fill();
  ctx.fillStyle='#fff';ctx.fillRect(198,8,96,86);ctx.strokeStyle='#cad5de';ctx.strokeRect(198,8,96,86);ctx.fillStyle='#526675';ctx.font='10px system-ui';ctx.fillText('Head XZ (world)',202,20);
  const path=fit.paths[i],trail=v=>{const q=fit.inset.point(v);return [202+q[0],27+q[1]];};ctx.strokeStyle=colors[i%colors.length];ctx.lineWidth=1;ctx.beginPath();path.forEach((v,j)=>{const q=trail(v);j?ctx.lineTo(...q):ctx.moveTo(...q);});ctx.stroke();ctx.beginPath();ctx.arc(...trail(path[0]),2.5,0,Math.PI*2);ctx.stroke();ctx.fillStyle=colors[i%colors.length];ctx.beginPath();ctx.arc(...trail(path[state.frame]),3,0,Math.PI*2);ctx.fill();axes(ctx,211,81,9);
 });
 curve('head-curve',c.panels.map(p=>p.motion.map(v=>v[15][1]-v[0][1])),c.panels.map(p=>p.label),colors);
 curve('imu-curve',[0,1,2].map(j=>c.acceleration.map(v=>v[j])),['X','Y','Z'],['#c75544','#28885e','#146f90']);
 curve('head-world-displacement',c.panels.map(p=>p.motion.map(v=>Math.hypot(v[15][0]-p.motion[0][15][0],v[15][2]-p.motion[0][15][2]))),c.panels.map(p=>p.label),colors);
 const ctx=$('head-world-path').getContext('2d');ctx.clearRect(0,0,850,280);ctx.font='11px system-ui';
 fit.paths.forEach((path,i)=>{ctx.strokeStyle=colors[i%colors.length];ctx.fillStyle=colors[i%colors.length];ctx.lineWidth=1.7;ctx.fillText(c.panels[i].label,45+i*155,13);const point=v=>{const q=fit.large.point(v);return [40+q[0],35+q[1]];};ctx.beginPath();path.forEach((v,j)=>{j?ctx.lineTo(...point(v)):ctx.moveTo(...point(v));});ctx.stroke();ctx.beginPath();ctx.arc(...point(path[0]),3,0,Math.PI*2);ctx.stroke();ctx.beginPath();ctx.arc(...point(path[state.frame]),4,0,Math.PI*2);ctx.fill();});
 axes(ctx,55,240,18);const bar=Math.min(.5,100/fit.large.scale);ctx.strokeStyle='#526675';ctx.fillStyle='#526675';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(715,260);ctx.lineTo(715+bar*fit.large.scale,260);ctx.stroke();ctx.fillText(`${bar.toFixed(2)} m`,715,276);
}
function curve(id,series,labels,palette){const ctx=$(id).getContext('2d'),width=850,height=190;ctx.clearRect(0,0,width,height);const values=series.flat(),lo=Math.min(...values),hi=Math.max(...values),range=Math.max(hi-lo,.01);ctx.fillStyle='#5b7080';ctx.font='11px system-ui';ctx.fillText(hi.toFixed(2),2,24);ctx.fillText(lo.toFixed(2),2,171);series.forEach((data,j)=>{ctx.strokeStyle=palette[j%palette.length];ctx.lineWidth=1.5;ctx.beginPath();data.forEach((v,i)=>{const x=45+i/(data.length-1)*785,y=167-(v-lo)/range*140;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();ctx.fillStyle=palette[j%palette.length];ctx.fillText(labels[j],45+j*155,12);});ctx.strokeStyle='#172f4480';const x=45+state.frame/(state.case.frames-1)*785;ctx.beginPath();ctx.moveTo(x,20);ctx.lineTo(x,170);ctx.stroke();ctx.fillStyle='#5b7080';ctx.fillText('0 s',45,186);ctx.fillText(`${state.case.timestamps.at(-1).toFixed(2)} s`,785,186);}
function tick(now){if(state.playing&&state.case){const step=(now-state.last)/1000*state.case.fps*Number($('speed').value);if(step>=1){state.frame=(state.frame+Math.floor(step))%state.case.frames;state.last=now;draw();}}requestAnimationFrame(tick);}
$('step').onchange=()=>loadStep().catch(fail);$('case').onchange=()=>loadCase().catch(fail);$('search').oninput=()=>{cases();loadCase().catch(fail);};$('play').onclick=()=>{if(!state.case)return;state.playing=!state.playing;state.last=performance.now();$('play').textContent=state.playing?'❚❚ 暂停':'▶ 播放';};$('frame').oninput=()=>{state.frame=Number($('frame').value);draw();};$('camera').onclick=()=>{state.yaw=-.7;state.pitch=.12;draw();};
$('top-view').onclick=()=>{state.pitch=Math.PI/2;draw();};$('world-position').onchange=draw;
$('review-note').oninput=()=>{try{const notes=JSON.parse(localStorage.getItem('itm-experiment-notes')||'{}');notes[`${state.step.id}/${state.case.motion_id}`]=$('review-note').value;localStorage.setItem('itm-experiment-notes',JSON.stringify(notes));}catch{}};
$('download-notes').onclick=()=>{const blob=new Blob([localStorage.getItem('itm-experiment-notes')||'{}'],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='itm-qualitative-review.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
function fail(error){$('status').textContent=error.message;document.body.dataset.ready='error';}
async function init(){const steps=await json('/api/analysis');$('step').innerHTML=steps.map(s=>`<option value="${esc(s.id)}">${esc(s.title)}</option>`).join('');const params=new URLSearchParams(location.search);if(steps.some(s=>s.id===params.get('step')))$('step').value=params.get('step');else if(steps.length)$('step').value=steps.at(-1).id;await loadStep();if(state.step.cases.some(r=>r.motion_id===params.get('case'))){$('case').value=params.get('case');await loadCase();}}
init().catch(fail);requestAnimationFrame(tick);
