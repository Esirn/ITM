'use strict';
const requested=new URLSearchParams(location.search).get('experiment');
const stress=['delay','mount'].includes(requested);
const experiment=stress||['side','channel'].includes(requested)?requested:null;
const repeat=Boolean(experiment) && !stress && new URLSearchParams(location.search).get('repeat')==='1';
const root=stress?'/analysis-assets/patent-forearm-'+experiment+'-20261126-v1':experiment?'/analysis-assets/patent-forearm-'+experiment+(repeat?'-replication':'')+'-20261124-v1':'/analysis-assets/patent-forearms-20261124-v1';
const get=id=>document.getElementById(id);
const sources=stress?['paired','mild','large','muted']:experiment==='side'?['paired','left','right','off']:experiment==='channel'?['paired','acc_swap','ori_swap','swapped']:['paired','swapped','off'];
const names={gt:'原始动作 GT',paired:'正确示范',swapped:'左右槽互换',off:'关闭 IMU',left:'仅左前臂',right:'仅右前臂',acc_swap:'仅加速度互换',ori_swap:'仅朝向互换'};
if(stress)Object.assign(names,{mild:experiment==='delay'?'单侧延迟 100 ms':'单侧偏转 15°',large:experiment==='delay'?'单侧延迟 150 ms':'单侧偏转 30°',muted:'关闭受干预侧'});
const colors=['#28343b','#276aa4','#d27a30','#348558','#8545a1'];
const edges=[[0,1],[1,4],[4,7],[7,10],[0,2],[2,5],[5,8],[8,11],[0,3],[3,6],[6,9],[9,12],[12,15],[9,13],[13,16],[16,18],[18,20],[9,14],[14,17],[17,19],[19,21]];
let sample,playing=false,request=0;
async function read(path,optional=false){
 const response=await fetch(root+'/'+path,{cache:'no-store'});
 if(optional&&response.status===404)return null;
 if(!response.ok)throw Error('无法读取 '+path+' ('+response.status+')');
 return response.json();
}
function table(metrics){
 const result=document.createElement('table');
 const fields=['left_rmse','right_rmse','left_peak_s','right_peak_s','jerk','matching'];
 const headings=['左 RMSE (m/s²)','右 RMSE (m/s²)','左峰时差 (s)','右峰时差 (s)','全身 jerk (m/s³)','Matching'];
 if(stress){fields.unshift('affected_rmse','other_rmse');headings.unshift('受干预侧 RMSE (m/s²)','另一侧 RMSE (m/s²)');}
 for(const values of [['条件',...headings],...sources.map(a=>[names[a],...fields.map(k=>metrics[a][k].toFixed(3))])]){
  const row=result.insertRow();for(const v of values)row.insertCell().textContent=v;
 }
 return result;
}
function draw(){
 if(!sample)return;
 const frame=Number(get('frame').value);
 for(const [i,arm] of ['gt',...sources].entries()){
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
 const curves=sources.map(a=>sample.clips[a].curves[side]);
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
 const s=await read('review/'+encodeURIComponent(id)+'.json');if(token!==request)return;
 sample=s;playing=false;get('play').textContent='播放';get('frame').value=0;get('frame').max=s.gt.length-1;
 get('caption').textContent=id+' · '+s.caption;
 get('poses').replaceChildren(...['gt',...sources].map(arm=>{const fig=document.createElement('figure'),cap=document.createElement('figcaption'),c=document.createElement('canvas');c.width=210;c.height=215;cap.textContent=names[arm];fig.append(cap,c);return fig;}));
 get('metrics').replaceChildren(table(Object.fromEntries(sources.map(a=>[a,s.clips[a].metrics]))));draw();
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
 if(p.finished<3)return;
 const list=await read('review_index.json',true);
 if(list&&list.ids.length!==get('source').options.length){
  const old=get('source').value;get('source').replaceChildren(...list.ids.map(id=>new Option(id,id)));
  get('review').hidden=false;if(old)get('source').value=old;else await select();
 }
 for(const [id,path,title] of [['first','first32.json','首权重、首采样种子 · 32 来源'],['full','summary.json',experiment&&!repeat&&!stress?'三权重 × 固定采样种子 · 157 来源':'三权重 × 三次采样 · 157 来源']]){
  if(get(id)||(id==='first'?p.finished<32*sources.length:p.status!=='completed'))continue;
  const r=await read(path,true);if(!r)continue;
  const div=document.createElement('div');div.id=id;const h=document.createElement('h3');h.textContent=title;
  const a=document.createElement('a');a.href=root+'/'+path;a.textContent='逐指标配对差值与区间';div.append(h,table((r.all157||r).means),a);get('reports').append(div);
 }
}
get('source').onchange=()=>select().catch(e=>get('state').textContent=e.message);
get('frame').oninput=draw;get('side').onchange=draw;
get('play').onclick=()=>{playing=!playing;get('play').textContent=playing?'暂停':'播放';};
setInterval(()=>{if(playing&&sample){get('frame').value=(Number(get('frame').value)+1)%sample.gt.length;draw();}},50);
if(experiment){
 const title=stress?(experiment==='delay'?'GPU 0 · 单侧前臂延迟':'GPU 1 · 单侧安装偏角'):experiment==='side'?'GPU 0 · 单侧佩戴对照':'GPU 1 · 加速度与朝向对照';
 document.title=title+(repeat?' · 采样重复':'');document.querySelector('header strong').textContent=document.title;
 if(repeat)document.querySelector('#review h2').textContent='首个新增采样种子 20261113 · 配对回看';
 document.querySelector('main h2').textContent='实验进度';
 document.querySelector('a[href$="run.log"]').href=root+'/run.log';
 const caption=document.querySelector('#signals').previousElementSibling;
 caption.textContent=['黑线为原始输入',...sources.map((a,i)=>['蓝','橙','绿','紫'][i]+'线为'+names[a])].join('，')+'。曲线均对原始示范评分，排除首尾各三帧。';
}
function update(){refresh().catch(e=>get('state').textContent=e.message);} update();setInterval(update,12000);
