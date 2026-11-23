const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const out=path.resolve(process.argv[2]);fs.mkdirSync(out,{recursive:false});
const pause=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const child=spawn('/home/a200/.cache/ms-playwright/chromium_headless_shell-1161/chrome-linux/headless_shell',['--no-sandbox','--disable-gpu','--remote-debugging-port=0',`--user-data-dir=${out}/profile`,'about:blank'],{stdio:['ignore','ignore','pipe']});let ws;const errors=[];
 try{
  const url=await new Promise((resolve,reject)=>{let s='';const timeout=setTimeout(()=>reject(Error('Chrome startup timeout')),15000);child.stderr.on('data',c=>{s+=c;const m=s.match(/DevTools listening on (ws:\/\/\S+)/);if(m){clearTimeout(timeout);resolve(m[1]);}});child.on('exit',c=>reject(Error('Chrome exit '+c)));});
  ws=new WebSocket(url);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});let id=0;const pending=new Map();
  ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);if(!p)return;pending.delete(d.id);clearTimeout(p.timeout);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result);}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails);else if(d.method==='Runtime.consoleAPICalled'&&d.params.type==='error')errors.push(d.params.args);};
  const send=(method,params={},sessionId)=>new Promise((resolve,reject)=>{const n=++id,timeout=setTimeout(()=>reject(Error('CDP timeout '+method)),30000);pending.set(n,{resolve,reject,timeout});ws.send(JSON.stringify({id:n,method,params,...(sessionId?{sessionId}:{})}));});
  const t=await send('Target.createTarget',{url:'about:blank'}),a=await send('Target.attachToTarget',{targetId:t.targetId,flatten:true}),session=a.sessionId;
  await send('Page.enable',{},session);await send('Runtime.enable',{},session);await send('Emulation.setDeviceMetricsOverride',{width:1520,height:1100,deviceScaleFactor:1,mobile:false},session);
  const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},session);if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/modality-stage1-20261103.html'},session);
  const deadline=Date.now()+45000;
  while(!(await evaluate("document.body?.dataset.ready==='true'"))){if(errors.length)throw Error(JSON.stringify(errors));if(Date.now()>deadline)throw Error('Page initialization timeout');await pause(100);}
  assert.equal(await evaluate("$('case').options.length"),157);assert.equal(await evaluate("$('measurement-case').options.length"),32);
  const mids=await evaluate('state.data.sources.map(s=>s.motion_id)');let views=0,seedDrawChecks=0,maxDirection=0,maxMetric=0,maxAcceleration=0;
  async function checkCase(mid,seed=20261012,draw=20261112){
   await evaluate(`(async()=>{$('case').value=${JSON.stringify(mid)};$('seed').value=${JSON.stringify(String(seed))};$('draw').value=${JSON.stringify(String(draw))};await loadCase();})()`);
   const r=await evaluate(`(()=>{state.yaw=.6;state.pitch=Math.PI/2;state.frame=state.case.frames-1;draw();const fit=layout();let direction=0,metric=0;for(const [i,p] of state.panels.entries()){const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);direction=Math.max(direction,Math.abs(b[0]-a[0]-v[0]+u[0]),Math.abs(b[1]-a[1]-v[1]+u[1]));}for(const c of errorCurves()){const p=state.panels.find(p=>p.arm===c.arm);metric=Math.max(metric,Math.abs(c.values.reduce((a,b)=>a+b,0)/c.values.length-p.metrics.observed_relative_position_mean_m));}return {panels:state.panels.length,direction,metric,finite:!($('summary').textContent+$('per-case').textContent+$('case-flags').textContent).match(/NaN|undefined/),semanticReady:state.panels.slice(1).every(p=>p.metrics.matching_score!=null&&p.metrics.R_precision_top1_32candidate!=null)};})()`);
   assert.equal(r.panels,3);assert(r.direction<1e-10&&r.metric<1e-8&&r.finite&&r.semanticReady);maxDirection=Math.max(maxDirection,r.direction);maxMetric=Math.max(maxMetric,r.metric);views++;
  }
  for(const mid of mids)await checkCase(mid);
  for(const seed of [20261012,20261013,20261014])for(const draw of [20261112,20261113,20261114])for(const mid of mids.slice(0,3)){await checkCase(mid,seed,draw);seedDrawChecks++;}
  const measured=await evaluate('state.measurement.per_source.map(s=>s.motion_id)');let measurementViews=0;
  for(const mid of measured){
   const r=await evaluate(`(async()=>{$('measurement-case').value=${JSON.stringify(mid)};await loadMeasurement();const m=state.mcase;let error=0;for(const key of Object.keys(operators)){$('operator').value=key;renderMeasurement();const a=m.accelerations[key],rms=Math.sqrt(a.reduce((sum,v,i)=>sum+v.reduce((s,x,k)=>s+(x-m.observed[i][k])**2,0),0)/a.length);error=Math.max(error,Math.abs(rms-m.metrics[key].vector_RMSE_all_m_s2));}return {error,frames:m.frames,ready:document.body.dataset.measurementReady,finite:!($('measurement-per-case').textContent+$('measurement-audit').textContent).match(/NaN|undefined/)};})()`);
   assert(r.error<1e-8&&r.frames>6&&r.ready==='true'&&r.finite);maxAcceleration=Math.max(maxAcceleration,r.error);measurementViews++;
  }
  const counts=await evaluate('Object.fromEntries(Object.keys(flags).map(k=>[k,state.data.sources.filter(s=>s.flags[k]).length]))');assert.deepEqual(counts,await evaluate('state.data.flag_counts'));
  await evaluate("$('camera').click();state.frame=0;$('play').click()");await pause(250);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('motions').scrollIntoView({block:'start'})");
  let png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'models.png'),Buffer.from(png.data,'base64'));
  await evaluate("$('measurement-caption').scrollIntoView({block:'start'})");png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'measurement.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',body_views:views,all_sources:157,panels_per_view:3,seed_draw_checks:seedDrawChecks,measurement_views:measurementViews,operators_per_measurement:6,head_planar_direction_max_error:maxDirection,head_curve_metric_max_error:maxMetric,acceleration_RMS_replay_max_error:maxAcceleration,console_errors:errors,human_semantics_passed:false};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
