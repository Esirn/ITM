// Check actual incremental/completed data in a real browser, without model calls.
const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const kind=process.argv[process.argv.indexOf('--kind')+1];assert(['imuposer','motionlab'].includes(kind));
const out=path.resolve(process.argv[2]),complete=process.argv.includes('--completed'),prepared=process.argv.includes('--prepared');fs.mkdirSync(out,{recursive:false});
const pause=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const child=spawn('/home/a200/.cache/ms-playwright/chromium_headless_shell-1161/chrome-linux/headless_shell',['--no-sandbox','--disable-gpu','--remote-debugging-port=0',`--user-data-dir=${out}/profile`,'about:blank'],{stdio:['ignore','ignore','pipe']});let ws;const errors=[];const deadline=Date.now()+840000;
 try{
  const url=await new Promise((resolve,reject)=>{let s='';const timeout=setTimeout(()=>reject(Error('Chrome startup timeout')),15000);child.stderr.on('data',c=>{s+=c;const m=s.match(/DevTools listening on (ws:\/\/\S+)/);if(m){clearTimeout(timeout);resolve(m[1]);}});child.on('exit',c=>reject(Error('Chrome exit '+c)));});
  ws=new WebSocket(url);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});let id=0;const pending=new Map();
  ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);if(!p)return;pending.delete(d.id);clearTimeout(p.timeout);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result);}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails);else if(d.method==='Runtime.consoleAPICalled'&&d.params.type==='error')errors.push(d.params.args);};
  const send=(method,params={},sessionId)=>new Promise((resolve,reject)=>{const n=++id,timeout=setTimeout(()=>reject(Error('CDP timeout '+method)),30000);pending.set(n,{resolve,reject,timeout});ws.send(JSON.stringify({id:n,method,params,...(sessionId?{sessionId}:{})}));});
  const t=await send('Target.createTarget',{url:'about:blank'}),a=await send('Target.attachToTarget',{targetId:t.targetId,flatten:true}),session=a.sessionId;
  await send('Page.enable',{},session);await send('Runtime.enable',{},session);await send('Emulation.setDeviceMetricsOverride',{width:1520,height:1100,deviceScaleFactor:1,mobile:false},session);
  const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},session);if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
  const stage=Number(process.argv[process.argv.indexOf('--stage')+1]),first=process.argv.includes('--first'),prepared=process.argv.includes('--prepared');
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/test-motionlab-20261102-v2.html'},session);
  while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(Date.now()>deadline)throw Error('Ready timeout');if(errors.length)throw Error('Page initialization error '+JSON.stringify(errors));await pause(60);}
  assert.equal(await evaluate("$('case').options.length"),512);
  assert.equal(await evaluate("document.querySelectorAll('#summary-table tbody tr').length"),prepared?0:kind==='imuposer'?6:2);
  assert(await evaluate("$('availability').textContent.includes('未认证')"));
  const all=await evaluate('state.live.examples.map(r=>r.motion_id)');
  // Initial32 IDs are published as a deterministic evaluator group, not selected by generation quality.
  const initial=await evaluate('state.live.first_group_ids');
  const mids=first?initial:all,seeds=[20261012,20261013,20261014],samples=kind==='imuposer'?[20261114]:stage===1?[20261112]:stage===2?[20261112,20261113]:[20261112,20261113,20261114];
  let views=0,metricError=0,directionError=0;
  for(const seed of seeds)for(const sample of samples)for(const mid of mids){
   if(Date.now()>deadline)throw Error('Browser deadline');
   await evaluate(`(async()=>{$('seed').value=${seed};$('sampling').value=${sample};$('case').value=${JSON.stringify(mid)};await loadCase();})()`);
   const r=await evaluate(`(()=>{state.yaw=.6;state.pitch=Math.PI/2;state.frame=state.case.frames-1;draw();snapshots();const gt=state.case.panels[0].motion,fit=layout();let metric=0,direction=0;for(const [i,p] of state.case.panels.entries()){const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);direction=Math.max(direction,Math.abs(b[0]-a[0]-v[0]+u[0]),Math.abs(b[1]-a[1]-v[1]+u[1]));if(p.metrics){const mean=p.motion.reduce((s,pose,j)=>s+Math.hypot(...[0,1,2].map(k=>pose[15][k]-pose[0][k]-gt[j][15][k]+gt[j][0][k])),0)/state.case.frames;metric=Math.max(metric,Math.abs(mean-p.metrics.observed_relative_position_mean_m));}}return {mid:state.case.motion_id,panels:state.case.panels.length,root:CONFIG.rootRelative?Math.max(...state.case.panels.flatMap(p=>p.motion.map(pose=>Math.max(...pose[0].map(Math.abs))))):0,unsupported:CONFIG.rootRelative?state.case.panels.find(p=>p.arm==='imuposer').metrics.matching_score==null&&state.case.panels.find(p=>p.arm==='imuposer').metrics.head_or_wrists_position_joint_proxy_m==null:true,pairedNoise:CONFIG.kind==='motionlab'?state.case.panels[1].page.provenance.native_noise_seed===state.case.panels[2].page.provenance.native_noise_seed:true,metric,direction,finite:!($('per-case').textContent+$('summary-table').textContent+$('populations').textContent).match(/NaN|undefined/)};})()`);
   assert.equal(r.mid,mid);assert.equal(r.panels,prepared?1:kind==='imuposer'?7:3);assert(r.finite&&r.metric<1e-8&&r.direction<1e-10&&r.root<1e-12&&r.unsupported&&r.pairedNoise);views++;metricError=Math.max(metricError,r.metric);directionError=Math.max(directionError,r.direction);
  }
  await evaluate("$('camera').click();state.frame=0;$('play').click()");await pause(250);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();document.documentElement.style.scrollBehavior='auto';$('motions').scrollIntoView({block:'start',behavior:'instant'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,kind+'-test-comparison.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',kind,stage,first,prepared,source_options:512,source_views:views,panels_per_view:prepared?1:kind==='imuposer'?7:3,head_curve_metric_error:metricError,head_top_direction_error:directionError,finite_tables:true,root_centered_XYZ:kind==='imuposer',unsupported_columns_not_filled:true,paired_noise_verified:kind==='motionlab',manual_semantic_admission:false,console_errors:errors,model_calls:0};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
