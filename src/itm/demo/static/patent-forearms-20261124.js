'use strict';
const requested=new URLSearchParams(location.search).get('experiment');
const repeatDraw=new URLSearchParams(location.search).get('draw');
const worker=new URLSearchParams(location.search).get('gpu');
const test=requested==='test' && ['0','1'].includes(worker);
const grid=test && new URLSearchParams(location.search).get('grid')==='1';
const gridRoot='/analysis-assets/patent-forearm-test-grid-20261127-v1';
let gridJob='', gridPlan=null;
const testRoot='/analysis-assets/patent-forearm-test-20261126-v1';
const combined=test||requested==='combined' && ['0','1'].includes(worker);
const combinedRoot='/analysis-assets/patent-forearm-combined-20261126-v1';
const replication=combined||requested==='replicate' && ['20261113','20261114'].includes(repeatDraw);
const feedback=replication||['shared','local'].includes(requested);
const repeatRoot='/analysis-assets/patent-forearm-feedback-repeat-20261126-v1';
const stress=['delay','mount'].includes(requested);
const experiment=feedback||stress||['side','channel'].includes(requested)?requested:null;
const repeat=Boolean(experiment) && !feedback && !stress && new URLSearchParams(location.search).get('repeat')==='1';
const feedbackRoot='/analysis-assets/patent-forearm-feedback-20261126-v1';
const root=grid?gridRoot+'/'+worker:test?testRoot+'/'+worker:combined?combinedRoot+'/'+worker:replication?repeatRoot+'/'+repeatDraw:feedback?feedbackRoot+'/'+experiment:stress?'/analysis-assets/patent-forearm-'+experiment+'-20261126-v1':experiment?'/analysis-assets/patent-forearm-'+experiment+(repeat?'-replication':'')+'-20261124-v1':'/analysis-assets/patent-forearms-20261124-v1';
const get=id=>document.getElementById(id);
const sources=combined?['paired','shared','local','combined']:replication?['paired','shared','local']:feedback?['paired',experiment]:stress?['paired','mild','large','muted']:experiment==='side'?['paired','left','right','off']:experiment==='channel'?['paired','acc_swap','ori_swap','swapped']:['paired','swapped','off'];
const names={gt:'原始动作 GT',paired:'正确示范',swapped:'左右槽互换',off:'关闭 IMU',left:'仅左前臂',right:'仅右前臂',acc_swap:'仅加速度互换',ori_swap:'仅朝向互换'};
if(feedback)Object.assign(names,{combined:'共同平移＋双臂差异修正',paired:'相同 IMU 条件 · 无采样反馈',shared:'全身共同平移反馈',local:'左右臂分别绕肩修正'});
if(stress)Object.assign(names,{mild:experiment==='delay'?'单侧延迟 100 ms':'单侧偏转 15°',large:experiment==='delay'?'单侧延迟 150 ms':'单侧偏转 30°',muted:'关闭受干预侧'});
const colors=['#28343b','#276aa4','#d27a30','#348558','#8545a1'];
const edges=[[0,1],[1,4],[4,7],[7,10],[0,2],[2,5],[5,8],[8,11],[0,3],[3,6],[6,9],[9,12],[12,15],[9,13],[13,16],[16,18],[18,20],[9,14],[14,17],[17,19],[19,21]];
let sample,playing=false,request=0;
const visibleArms=()=>combined?sources:feedback?['paired','shared','local'].filter(a=>sample?.clips[a]):sources;
async function read(path,optional=false){
 const base=grid && path!=='progress.json'?root+'/'+gridJob:root;
 const response=await fetch(base+'/'+path,{cache:'no-store'});
 if(optional&&response.status===404)return null;
 if(!response.ok)throw Error('无法读取 '+path+' ('+response.status+')');
 return response.json();
}
function table(metrics,arms=sources){
 const result=document.createElement('table');
 const fields=['left_rmse','right_rmse','left_peak_s','right_peak_s','jerk','matching'];
 const headings=['左 RMSE (m/s²)','右 RMSE (m/s²)','左峰时差 (s)','右峰时差 (s)','全身 jerk (m/s³)','Matching'];
 if(feedback){fields.splice(2,0,'relative_accel_rmse');headings.splice(2,0,'左右加速度之差 RMSE (m/s²)');}
 if(stress){fields.unshift('affected_rmse','other_rmse');headings.unshift('受干预侧 RMSE (m/s²)','另一侧 RMSE (m/s²)');}
 for(const values of [['条件',...headings],...arms.map(a=>[names[a],...fields.map(k=>metrics[a][k].toFixed(3))])]){
  const row=result.insertRow();for(const v of values)row.insertCell().textContent=v;
 }
 return result;
}
function quality(report){
 const result=document.createElement('table');
 const header=result.insertRow();
 for(const v of ['质量指标','共同来源数',...sources.map(a=>names[a])])header.insertCell().textContent=v;
 for(const [k,label,scale] of [['bone_length_sd_m','骨长时间标准差 (mm)',1000],['contact_coverage','近地接触覆盖率 (%)',100],['contact_speed_m_s','接触期水平脚速 (m/s)',1],['penetration_m','平均地面穿透 (mm)',1000]]){
  const stat=report.geometry[k],row=result.insertRow();
  for(const v of [label,stat.n,...sources.map(a=>stat.n?(scale*stat.means[a]).toFixed(3):'—')])row.insertCell().textContent=v;
 }
 return result;
}
function draw(){
 if(!sample)return;
 const frame=Number(get('frame').value);
 for(const [i,arm] of ['gt',...visibleArms()].entries()){
  const ctx=get('poses').querySelectorAll('canvas')[i].getContext('2d');
  const pose=(arm==='gt'?sample.gt:sample.clips[arm].motion)[frame];
  const xy=j=>[105+(pose[j][0]-pose[0][0])*83,203-pose[j][1]*83];
  ctx.clearRect(0,0,210,215);ctx.lineWidth=2;
  for(const [a,b] of edges){
   ctx.strokeStyle=a===18?'#276aa4':a===19?'#d27a30':'#455c6c';
   ctx.beginPath();ctx.moveTo(...xy(a));ctx.lineTo(...xy(b));ctx.stroke();
  }
 }
 const ctx=get('signals').getContext('2d'), side=get('side').value;
 const curves=visibleArms().map(a=>sample.clips[a].curves[side]);
 if(feedback)get('signals').previousElementSibling.textContent=['黑线为输入',...visibleArms().map((a,i)=>['蓝','橙','绿','紫'][i]+'线为'+names[a])].join('，');
 const all=[curves[0].input,...curves.map(c=>c.prediction)], n=all[0].length;
 const ymax=Math.max(1,...all.flat());ctx.clearRect(0,0,900,160);
 all.forEach((v,i)=>{ctx.strokeStyle=colors[i];ctx.lineWidth=2;ctx.beginPath();v.forEach((s,k)=>{
  const x=45+846*k/Math.max(1,n-1),y=143-123*s/ymax;if(k)ctx.lineTo(x,y);else ctx.moveTo(x,y);
 });ctx.stroke();});
 ctx.fillText(ymax.toFixed(1),4,20);ctx.fillText('0',12,145);
 const t=curves[0].frames.indexOf(frame);
 if(t>=0){const x=45+846*t/Math.max(1,n-1);ctx.strokeStyle='#777';ctx.beginPath();ctx.moveTo(x,8);ctx.lineTo(x,145);ctx.stroke();}
}
async function select(){
 const id=get('source').value,token=++request;
 const s=await read('review/'+encodeURIComponent(id)+'.json');
 if(feedback&&!replication){
  const other=experiment==='shared'?'local':'shared';
  const response=await fetch(feedbackRoot+'/'+other+'/review/'+encodeURIComponent(id)+'.json',{cache:'no-store'});
  if(response.ok){const peer=await response.json();if(peer.mid===id)s.clips[other]=peer.clips[other];}
 }
 if(token!==request)return;
 sample=s;playing=false;get('play').textContent='播放';get('frame').value=0;get('frame').max=s.gt.length-1;
 get('caption').textContent=id+' · '+s.caption;
 get('poses').replaceChildren(...['gt',...visibleArms()].map(arm=>{const fig=document.createElement('figure'),cap=document.createElement('figcaption'),c=document.createElement('canvas');c.width=210;c.height=215;cap.textContent=names[arm];fig.append(cap,c);return fig;}));
 get('metrics').replaceChildren(table(Object.fromEntries(visibleArms().map(a=>[a,s.clips[a].metrics])),visibleArms()));draw();
}
function endTime(seconds,updated){
 if(!Number.isFinite(seconds))return '测速中';
 const date=new Date(new Date(updated).getTime()+seconds*1000);
 return Math.ceil(seconds/60)+' 分钟，约 '+date.toLocaleString('zh-CN',{timeZone:'Asia/Singapore',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false})+'（UTC+8）';
}
async function refresh(){
 const p=await read('progress.json');
 if(stress && p.status==='waiting'){
  const previous=experiment==='delay'?'side':'channel';
  const r=await fetch('/analysis-assets/patent-forearm-'+previous+'-replication-20261124-v1/progress.json',{cache:'no-store'});
  if(r.ok){const current=await r.json();p.predecessor_eta_seconds=current.eta_seconds;p.message+='（前序 '+current.finished+'/'+current.total+'）';}
 }
 const states={prepared:'已就绪',waiting:'等待 GPU',running:'运行中',loading:'加载中',failed:'失败',completed:'已完成'};
 get('state').textContent=[states[p.status]||p.status,p.error||p.message||p.job||'',p.status==='running'?'预计剩余 '+endTime(p.eta_seconds,p.updated):'',p.status==='waiting'&&Number.isFinite(p.predecessor_eta_seconds)?'上批预计剩余 '+Math.ceil(p.predecessor_eta_seconds/60)+' 分钟':'','更新 '+p.updated].filter(Boolean).join(' · ');
 get('progress').max=p.total;get('progress').value=p.finished;get('counts').textContent='已核验 '+p.finished+'/'+p.total+' 个输出；新增采样 '+p.generated+'/'+p.planned_new;
 if(p.finished<sources.length)return;
 if(grid){
  if(!gridPlan)gridPlan=await (await fetch(gridRoot+'/plan.json')).json();
  const jobs=gridPlan.jobs.filter((j,i)=>i%2===Number(worker));
  let choice=get('grid-job');
  if(!choice){
   const label=document.createElement('label');label.textContent='回看权重与采样种子 ';
   choice=document.createElement('select');choice.id='grid-job';choice.add(new Option('跟随当前实验',''));
   jobs.forEach(j=>choice.add(new Option(j.training_seed+' / '+j.sampling_seed,j.id)));
   choice.onchange=update;label.append(choice);get('review').prepend(label);
  }
  jobs.forEach((j,i)=>choice.options[i+1].disabled=i>p.cell_index);
  const selected=choice.value||p.job;
  if(gridJob!==selected){
   gridJob=selected;sample=null;playing=false;request++;get('source').replaceChildren();get('reports').replaceChildren();
   get('review').querySelector('h2').textContent=selected+' · 固定首 32 个来源';
  }
  get('counts').textContent='本卡 '+p.generated+'/'+p.planned_new+' 个动作 · 当前组合 '+p.cell_sources+'/512 个来源 · 本组合预计剩余 '+endTime(p.cell_eta_seconds,p.updated);
 }
 const list=await read('review_index.json',true);
 if(list&&list.ids.length!==get('source').options.length){
  const old=get('source').value;get('source').replaceChildren(...list.ids.map(id=>new Option(id,id)));
  get('review').hidden=false;
  if(old)get('source').value=old;
  else {const initial=new URLSearchParams(location.search).get('mid');if(list.ids.includes(initial))get('source').value=initial;await select();}
 }
 if(feedback && !replication && sample && visibleArms().length<3 && !playing){
  const peer=experiment==='shared'?'local':'shared';
  const response=await fetch(feedbackRoot+'/'+peer+'/review_index.json',{cache:'no-store'});
  if(response.ok && (await response.json()).ids.includes(sample.mid))await select();
 }
 if(feedback && !replication && p.status==='completed' && !get('joint-report')){
  const response=await fetch(feedbackRoot+'/summary.json',{cache:'no-store'});
  if(response.ok){const report=await response.json();const section=document.createElement('section');section.id='joint-report';
   const title=document.createElement('h3');title.textContent='三种方法 · 共同 157 个来源';
   const link=document.createElement('a');link.href=feedbackRoot+'/summary.json';link.textContent='三种方法的配对差值及 95% 区间';
   section.append(title,table(report.all157.means,['paired','shared','local']),link);get('reports').append(section);}
 }
 if(test){
  const reportRoot=grid?root+'/'+gridJob:testRoot;
  const reports=[['test-pilot',reportRoot+'/first32.json','预定首组 · 32 个 test 来源'],['test-full',reportRoot+'/summary.json','全部 512 个 test 来源']];
  if(grid)reports.push(['test-grid',gridRoot+'/summary.json','三份权重 × 三次采样 · 512 个来源']);
  for(const [id,url,title] of reports){
   if(get(id))continue;
   if(grid){
    if(id==='test-grid' && p.status!=='completed')continue;
    if(gridJob===p.job && (id==='test-pilot'?p.cell_sources<32:id==='test-full' && p.cell_sources<512))continue;
   }else if(id==='test-pilot'?p.generated<64:p.status!=='completed')continue;
   const response=await fetch(url,{cache:'no-store'});if(!response.ok)continue;
   const report=await response.json(),section=document.createElement('section'),h=document.createElement('h3'),link=document.createElement('a');
   section.id=id;h.textContent=title;link.href=url;link.textContent='配对差值、区间与质量指标分母';
   section.append(h,table(report.means),quality(report),link);
   if(report.generation){
    const t=document.createElement('table'),keys=['Matching','R@1','R@2','R@3','FID','Diversity_300'];
    for(const cells of [['条件',...keys],...sources.map(a=>[names[a],...keys.map(k=>report.generation[a][k].toFixed(3))])]){
     const row=t.insertRow();for(const v of cells)row.insertCell().textContent=v;
    }
    section.append(t);
   }
   get('reports').append(section);
  }
  return;
 }
 if(combined && p.generated>=32 && !get('combined-pilot')){
  const response=await fetch(combinedRoot+'/first32.json',{cache:'no-store'});
  if(response.ok){
   const r=await response.json(),section=document.createElement('section'),h=document.createElement('h3'),link=document.createElement('a');
   section.id='combined-pilot';h.textContent='32 个共同来源 · 同一权重、两次采样';
   link.href=combinedRoot+'/first32.json';link.textContent='逐来源配对差值与 95% 区间';
   section.append(h,table(r.means),quality(r),link);get('reports').append(section);
  }
 }
 if(replication && p.status==='completed' && !get('nine-cells')){
  const reportRoot=combined?combinedRoot:repeatRoot;
  const response=await fetch(reportRoot+'/summary.json',{cache:'no-store'});
  if(response.ok){
   const report=await response.json(),section=document.createElement('section'),title=document.createElement('h3'),link=document.createElement('a');
   section.id='nine-cells';title.textContent='三权重 × 三次采样 · 全部 157 来源';
   link.href=reportRoot+'/summary.json';link.textContent='全体及左右差异较大 40 条的配对区间';
   section.append(title,table(report.all157.means),quality(report.all157),link);get('reports').append(section);
  }
 }
 for(const [id,path,title] of [['first','first32.json','首权重、首采样种子 · 32 来源'],['full','summary.json',combined?'本卡全部权重与噪声组合 · 157 来源':feedback||experiment&&!repeat&&!stress?'三权重 × 固定采样种子 · 157 来源':'三权重 × 三次采样 · 157 来源']]){
  if(get(id)||(id==='first'?p.finished<32*sources.length:p.status!=='completed'))continue;
  const jointPilot=feedback&&!replication&&id==='first';
  const r=await read(jointPilot?'../first32.json':path,true);if(!r)continue;
  const div=document.createElement('div');div.id=id;const h=document.createElement('h3');h.textContent=title;
  const a=document.createElement('a');a.href=(jointPilot?feedbackRoot:root)+'/'+path;a.textContent='逐指标配对差值与区间';div.append(h,table((r.all157||r).means,jointPilot?['paired','shared','local']:sources),a);if(replication)div.append(quality(r.all157||r));get('reports').append(div);
 }
}
get('source').onchange=()=>select().catch(e=>get('state').textContent=e.message);
get('frame').oninput=draw;get('side').onchange=draw;
get('play').onclick=()=>{playing=!playing;get('play').textContent=playing?'暂停':'播放';};
setInterval(()=>{if(playing&&sample){get('frame').value=(Number(get('frame').value)+1)%sample.gt.length;draw();}},50);
if(experiment){
 const title=grid?('GPU '+worker+' · 双前臂 test 跨种子复核'):test?('GPU '+worker+' · 双前臂反馈 · 来源隔离 test'):combined?('GPU '+worker+' · 双前臂共同与差异修正'):replication?('GPU '+(repeatDraw==='20261113'?'0':'1')+' · 双前臂三路复核 · 采样 '+repeatDraw):feedback?(experiment==='shared'?'GPU 0 · 双前臂共同平移反馈':'GPU 1 · 左右臂分别绕肩修正'):stress?(experiment==='delay'?'GPU 0 · 单侧前臂延迟':'GPU 1 · 单侧安装偏角'):experiment==='side'?'GPU 0 · 单侧佩戴对照':'GPU 1 · 加速度与朝向对照';
 document.title=title+(repeat?' · 采样重复':'');document.querySelector('header strong').textContent=document.title;
 if(replication)document.querySelector('#review h2').textContent='首个权重 20261012 · 采样 '+(combined?(worker==='0'?'20261113':'20261114'):repeatDraw)+' · 配对回看';
 if(test)document.querySelector('#review h2').textContent='test 动作对照 · 权重 20261012 · 采样 20261112';
 if(repeat)document.querySelector('#review h2').textContent='首个新增采样种子 20261113 · 配对回看';
 document.querySelector('main h2').textContent='实验进度';
 document.querySelector('a[href$="run.log"]').href=root+'/run.log';
 const caption=document.querySelector('#signals').previousElementSibling;
 caption.textContent=['黑线为原始输入',...sources.map((a,i)=>['蓝','橙','绿','紫'][i]+'线为'+names[a])].join('，')+'。曲线均对原始示范评分，排除首尾各三帧。';
}
function update(){refresh().catch(e=>get('state').textContent=e.message);} update();setInterval(update,12000);
