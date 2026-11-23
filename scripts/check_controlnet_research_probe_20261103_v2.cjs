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

  const arms=Number(process.argv[process.argv.indexOf('--arms')+1]);assert([2,3,4,5].includes(arms));
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/controlnet-probe-20261103-v2.html'},session);
  while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(errors.length)throw Error(JSON.stringify(errors));if(Date.now()>deadline)throw Error('Page initialization timeout');await pause(60);}
  assert.equal(await evaluate("$('case').options.length"),32);assert.equal(await evaluate('state.live.completed_arms.length'),arms);assert.equal(await evaluate('state.live.summary.length'),arms);
  const mids=await evaluate('state.live.examples.map(e=>e.motion_id)');let views=0,maxDirection=0,maxMetric=0;
  for(const mid of mids){
   await evaluate(`(async()=>{$('case').value=${JSON.stringify(mid)};await loadCase();})()`);
   const r=await evaluate(`(()=>{state.yaw=.6;state.pitch=Math.PI/2;state.frame=state.case.frames-1;draw();const fit=layout();let direction=0,metric=0;for(const [i,p] of state.panels.entries()){const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);direction=Math.max(direction,Math.abs(b[0]-a[0]-v[0]+u[0]),Math.abs(b[1]-a[1]-v[1]+u[1]));}for(const c of errorCurves()){const p=state.panels.find(p=>p.arm===c.arm);metric=Math.max(metric,Math.abs(c.values.reduce((a,b)=>a+b,0)/c.values.length-p.metrics.observed_relative_position_mean_m));}return {panels:state.panels.length,rows:state.live.summary.length,direction,metric,finite:!($('summary').textContent+$('per-case').textContent+$('effects').textContent+$('branch-traces').textContent).match(/NaN|undefined/),semanticReady:state.panels.filter(p=>p.metrics).every(p=>p.metrics.matching_score!=null&&p.metrics.R_precision_top1_32candidate!=null)};})()`);
   assert.equal(r.panels,arms+1);assert.equal(r.rows,arms);assert(r.direction<1e-10&&r.metric<1e-8&&r.finite&&r.semanticReady);views++;maxDirection=Math.max(maxDirection,r.direction);maxMetric=Math.max(maxMetric,r.metric);
  }
  await evaluate("$('camera').click();state.frame=0;$('play').click()");await pause(250);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('motions').scrollIntoView({block:'start'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'controlnet-probe.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',views,conditions:arms,panels_per_view:arms+1,head_planar_direction_max_error:maxDirection,head_curve_metric_max_error:maxMetric,all_semantic_columns_bound:true,console_errors:errors,manual_semantics_passed:false};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
