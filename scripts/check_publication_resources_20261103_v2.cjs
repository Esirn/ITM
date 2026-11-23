const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const out=path.resolve(process.argv[2]);fs.mkdirSync(out,{recursive:false});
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

  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/resources-20261103-v2.html'},session);
  while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(errors.length)throw Error(JSON.stringify(errors));if(Date.now()>deadline)throw Error('Page initialization timeout');await pause(60);}
  assert.equal(await evaluate("$('case').options.length"),3);assert.equal(await evaluate('state.live.completed_models.length'),8);
  const mids=await evaluate('state.live.examples.map(e=>e.motion_id)');let views=0,maxDirection=0,maxMetric=0;
  for(const mid of mids){
   await evaluate(`(async()=>{$('case').value=${JSON.stringify(mid)};await loadCase();})()`);
   const r=await evaluate(`(()=>{state.pitch=Math.PI/2;state.yaw=.6;state.frame=state.gt.frames-1;draw();const fit=layout(),gt=state.panels[0].motion;let direction=0,metric=0;for(const [i,p] of state.panels.entries()){const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);direction=Math.max(direction,Math.abs(b[0]-a[0]-v[0]+u[0]),Math.abs(b[1]-a[1]-v[1]+u[1]));if(p.metrics){const m=p.motion.reduce((s,pose,j)=>s+Math.hypot(...pose[15].map((v,k)=>v-gt[j][15][k])),0)/gt.length;metric=Math.max(metric,Math.abs(m-p.metrics.observed_relative_position_mean_m));}}return {panels:state.panels.length,rows:state.rows.length,root:Math.max(...state.panels.flatMap(p=>p.motion.map(pose=>Math.max(...pose[0].map(Math.abs))))),finite:!($('cost-table').textContent+$('pose-table').textContent).match(/NaN|undefined/),direction,metric,allFive:state.rows.every(r=>r.measurements.length===5),allHistoricallyVerified:state.rows.every(r=>r.historical_feature_max_abs<=2e-5&&r.historical_motion_max_abs_m<=2e-5)};})()`);
   assert.equal(r.panels,9);assert.equal(r.rows,8);assert(r.root<1e-12&&r.finite&&r.direction<1e-10&&r.metric<1e-8&&r.allFive&&r.allHistoricallyVerified);views++;maxDirection=Math.max(maxDirection,r.direction);maxMetric=Math.max(maxMetric,r.metric);
  }
  await evaluate("$('camera').click();state.frame=0;$('play').click()");await pause(250);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('motions').scrollIntoView({block:'start'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'resource-motions.png'),Buffer.from(png.data,'base64'));
  await evaluate("$('cost-table').scrollIntoView({block:'start'})");const costs=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'resource-costs.png'),Buffer.from(costs.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',views,panels:9,raw_repeats_per_model_length:5,root_centered_XYZ:true,head_curve_metric_max_error:maxMetric,head_planar_direction_max_error:maxDirection,console_errors:errors,manual_semantics_passed:false};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
