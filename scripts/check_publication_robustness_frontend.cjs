// Check actual incremental/completed data in a real browser, without model calls.
const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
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
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/robustness-review.html'},session);
  while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(Date.now()>deadline)throw Error('Ready timeout');await pause(60);}
  assert.equal(await evaluate("$('case').options.length"),32);
  assert.equal(await evaluate("document.querySelectorAll('#summary-table tbody tr').length"),complete?12:prepared?6:7);
  const mids=await evaluate("[...$('case').options].map(o=>o.value)"),variants=['acc_noise','mount_rotation','middle_gap'];let pages=0,frames=0,maxError=0,maxMetricError=0;
  const seeds=complete?[20261012,20261013,20261014]:[20261012],samples=complete?[20261112,20261113,20261114]:[20261112];
  async function checkView(expected){const r=await evaluate(`(()=>{state.frame=state.case.frames-1;state.yaw=.6;state.pitch=Math.PI/2;draw();const fit=layout(),gt=state.case.panels[0].motion;let error=0,metricError=0;for(const [i,p] of state.case.panels.entries()){const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);error=Math.max(error,Math.abs(b[0]-a[0]-v[0]+u[0]),Math.abs(b[1]-a[1]-v[1]+u[1]));if(p.metrics){const value=p.motion.reduce((sum,pose,j)=>sum+Math.hypot(...[0,1,2].map(k=>pose[15][k]-pose[0][k]-gt[j][15][k]+gt[j][0][k])),0)/state.case.frames;metricError=Math.max(metricError,Math.abs(value-p.metrics.observed_relative_position_mean_m));}}return {panels:state.case.panels.length,error,metricError,frames:state.case.frames,finite:!($('summary-table').textContent+$('per-case').textContent).match(/NaN|undefined/),missing:state.case.signalSource.valid_frames.filter(v=>!v).length,variant:$('variant').value};})()`);
   assert.equal(r.panels,expected);assert(r.error<1e-10&&r.metricError<1e-8&&r.finite);assert.equal(r.missing,r.variant==='middle_gap'?Math.floor(.6*r.frames)-Math.floor(.4*r.frames):0);pages++;frames+=r.frames;maxError=Math.max(maxError,r.error);maxMetricError=Math.max(maxMetricError,r.metricError);}
  for(const seed of seeds)for(const sample of samples)for(const mid of mids)for(const variant of variants){
   if(Date.now()>deadline)throw Error('Whole browser deadline');
   await evaluate(`(async()=>{$('mode').value='methods';$('seed').value=${seed};$('sampling').value=${sample};$('case').value=${JSON.stringify(mid)};$('variant').value=${JSON.stringify(variant)};await loadCase();})()`);
   await checkView(complete?6:prepared||variant!=='acc_noise'?4:5);
  }
  for(const arm of ['absolute','controlnet'])for(const mid of mids){
   await evaluate(`(async()=>{$('mode').value='conditions';$('arm').value=${JSON.stringify(arm)};$('seed').value=20261012;$('sampling').value=20261112;$('case').value=${JSON.stringify(mid)};$('variant').value='middle_gap';await loadCase();})()`);
   await checkView(complete?6:prepared||arm==='controlnet'?3:4);
  }
  await evaluate("$('camera').click();state.frame=0;$('play').click()");await pause(300);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('motions').scrollIntoView({block:'start'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'robustness-comparison.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',completed:complete,prepared,views:pages,frames,source_options:32,conditions:variants,head_top_direction_error:maxError,head_curve_metric_error:maxMetricError,metric_tables_finite:true,summary_rows:complete?12:prepared?6:7,missing_frames_drawn_as_gaps:true,console_errors:errors,model_calls:0};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
