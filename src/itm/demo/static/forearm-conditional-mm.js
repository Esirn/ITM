'use strict';
const base='/analysis-assets/patent-forearm-conditional-mm-20261127-v1', el=id=>document.getElementById(id);
const names={paired:'无采样反馈',shared:'共同平移',local:'分别绕肩',combined:'组合修正'};
const edges=[[0,1],[0,2],[0,3],[1,4],[4,7],[7,10],[2,5],[5,8],[8,11],[3,6],[6,9],[9,12],[12,15],[9,13],[13,16],[16,18],[18,20],[9,14],[14,17],[17,19],[19,21]];
const unitFields={left_rmse:'左加速度误差 (m/s²)',right_rmse:'右加速度误差 (m/s²)',relative_accel_rmse:'左右差误差 (m/s²)',matching:'Matching',jerk:'全身 jerk (m/s³)'};
const diversityFields={mm45:'全身 MM（45 对）',mm9:'全身 MM（固定 9 对）',arm_spread:'肘腕分散度 (m)',leg_spread:'腿部分散度 (m)',root_spread:'根位置分散度 (m)',relative_accel_rmse:'左右差误差 (m/s²)'};
let plan, clips=[], playing=false, serial=0, selection='',templates=[];
async function load(url,optional=false){
 const r=await fetch(url,{cache:'no-store'});
 if(optional&&r.status===404)return null;
 if(!r.ok)throw Error('读取失败 '+r.status+' '+url);return r.json();
}
function options(id,values,preferred){
 const node=el(id),keys=values.map(String),value=keys.includes(node.value)?node.value:String(preferred);
 if([...node.options].map(o=>o.value).join()!==keys.join())node.replaceChildren(...keys.map(v=>new Option(names[v]||v,v)));
 node.value=keys.includes(value)?value:keys[0];
}
function table(rows,fields){
 const t=document.createElement('table');
 for(const values of [['条件',...Object.values(fields)],...Object.entries(rows).map(([k,v])=>[names[k]||k,...Object.keys(fields).map(f=>v[f].toFixed(3))])]){
  const row=t.insertRow();values.forEach(v=>row.insertCell().textContent=v);
 }
 return t;
}
function render(){
 const i=+el('frame').value;el('time').value=(i/20).toFixed(2)+' s';
 clips.forEach((clip,k)=>{
  const pose=clip[i],ctx=templates[k].getContext('2d');ctx.clearRect(0,0,275,225);
  // A fixed oblique view keeps forward motion visible. Each panel uses its first-frame horizontal root origin.
  const origin=clip[0][0],xy=j=>[138+77*((pose[j][0]-origin[0])*.9+(pose[j][2]-origin[2])*.43),201-77*pose[j][1]];
  for(const [a,b] of edges){ctx.strokeStyle=[18,20].includes(b)?'#246694':[19,21].includes(b)?'#bd692e':'#495f6b';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(...xy(a));ctx.lineTo(...xy(b));ctx.stroke();}
 });
}
function end(s){
 if(!Number.isFinite(s.eta_seconds))return '测速中';
 return new Date(new Date(s.updated).getTime()+1000*s.eta_seconds).toLocaleTimeString('zh-CN',{timeZone:'Asia/Singapore',hour:'2-digit',minute:'2-digit'});
}
async function queues(){
 const states=await Promise.all([0,1].map(i=>load(base+'/'+i+'/progress.json')));
 el('queues').replaceChildren(...states.map((s,i)=>{
  const div=document.createElement('div'),bar=document.createElement('progress'),a=document.createElement('a');
  bar.max=s.planned_new;bar.value=s.generated;a.href=base+'/'+i+'/run.log';a.textContent='日志';
  const state=s.status==='failed'?s.error:s.status==='completed'?'已完成':'预计 '+end(s)+' 完成';
  div.append('GPU '+i+' ',bar,' '+s.generated+'/'+s.planned_new+' · '+state+' ',a);return div;
 }));
}
async function refresh(){
 const seq=++serial,w=el('weight').value,id=el('source').value,m=el('method').value;
 let available=await load(base+'/'+w+'/available/'+id+'.json',true)||{};
 const old=plan.historical[w];
 for(const d of plan.draws.slice(0,3))available[d]=old[d][id].review;
 if(seq!==serial)return;
 const draws=Object.keys(available).sort();
 options('a',draws,draws[0]);options('b',draws,draws.find(d=>+d===20261115)||draws[1]);
 const a=el('a').value,b=el('b').value,key=[w,id,m,a,b].join('/');
 if(key!==selection){
  const [x,y]=await Promise.all([a,b].map(d=>load('/analysis-assets/'+available[d])));
  if(seq!==serial)return;
  if(x.mid!==id||y.mid!==id)throw Error('来源不一致');
  clips=[x.gt,x.clips[m].motion,y.clips[m].motion];templates=[];
  el('poses').replaceChildren(...['GT','A · '+a,'B · '+b].map(n=>{
   const f=document.createElement('figure'),cap=document.createElement('figcaption'),c=document.createElement('canvas');
   c.width=275;c.height=225;cap.textContent=n;f.append(cap,c);templates.push(c);return f;
  }));
  selection=key;playing=false;el('play').textContent='播放';el('frame').max=x.gt.length-1;el('frame').value=0;el('caption').textContent=id+' · '+x.caption;
  el('single').replaceChildren(table({'采样 A':x.clips[m].metrics,'采样 B':y.clips[m].metrics},unitFields));render();
 }
 const [condition,weight,all]=await Promise.all([load(base+'/'+w+'/conditions/'+id+'.json',true),load(base+'/'+w+'/summary.json',true),load(base+'/summary.json',true)]);
 if(seq!==serial)return;
 el('condition').replaceChildren(condition?table(condition,diversityFields):'已可回看 '+draws.length+'/10 次采样，十次齐全后计算条件多样性。');
 el('population').replaceChildren();
 for(const [report,title] of [[weight,'权重 '+w],[all,'三份权重的来源内均值']]){
  if(!report)continue;
  const link=document.createElement('a');link.href=base+(report===all?'':'/'+w)+'/summary.json';link.textContent='查看配对区间';
  el('population').append(title,table(report.means,diversityFields),link);
 }
 if(!weight&&!all)el('population').textContent='该权重的 32 个来源各完成十次采样后汇总。';
}
function update(){refresh().catch(e=>el('error').textContent=e.message);}
(async()=>{
 plan=await load(base+'/plan.json');const query=new URLSearchParams(location.search);
 options('weight',plan.weights.map(w=>w.training_seed),query.get('weight')||20261012);options('source',plan.ids,query.get('mid')||plan.ids[0]);options('method',plan.arms,'combined');
 for(const id of ['weight','source','method','a','b'])el(id).onchange=update;
 el('frame').oninput=render;el('play').onclick=()=>{playing=!playing;el('play').textContent=playing?'暂停':'播放';};
 await Promise.all([refresh(),queues()]);
 setInterval(()=>{queues().catch(e=>el('error').textContent=e.message);update();},15000);
 setInterval(()=>{if(playing&&clips.length){el('frame').value=(+el('frame').value+1)%clips[0].length;render();}},50);
})().catch(e=>el('error').textContent=e.message);
