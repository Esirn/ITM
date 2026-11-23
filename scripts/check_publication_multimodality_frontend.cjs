// Check actual incremental/completed data in a real browser, without model calls.
const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const out=path.resolve(process.argv[2]),complete=process.argv.includes('--completed');fs.mkdirSync(out,{recursive:false});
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
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/multimodality-review.html'},session);
  while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(Date.now()>deadline)throw Error('Page ready timeout');await pause(60);}
  assert.equal(await evaluate("$('case').options.length"),32);assert.equal(await evaluate("$('seed').options.length"),3);assert.equal(await evaluate("$('sampling').options.length"),10);
  assert.equal(await evaluate('state.live.total_samples'),2240);assert.equal(await evaluate('state.live.reused_samples'),960);
  const data=await evaluate(`fetch(ROOT+'/summary.json').then(r=>r.json())`);assert.equal(data.per_condition.length,320);
  if(complete){assert.equal(data.status,'completed');assert.equal(data.counts.complete10,320);assert.equal(await evaluate('state.live.completed_samples'),2240);}
  let pages=0,frames=0,panelFrames=0,maxError=0;
  const mids=await evaluate('state.live.examples.map(r=>r.motion_id)'),models=await evaluate('state.live.models');
  for(const mid of mids)for(const model of models){
   if(Date.now()>deadline)throw Error('Browser whole deadline');
   await evaluate(`(async()=>{$('case').value=${JSON.stringify(mid)};$('arm').value=${JSON.stringify(model.arm)};$('seed').value=${model.training_seed||20261012};$('mode').value='repeats';await loadCase();})()`);
   const r=await evaluate("(()=>{state.frame=0;draw();state.frame=state.case.frames-1;draw();state.yaw=.7;state.pitch=Math.PI/2;draw();const fit=layout();let error=0;for(const [i,p] of state.case.panels.entries()){const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);error=Math.max(error,Math.abs(b[0]-a[0]-v[0]+u[0]),Math.abs(b[1]-a[1]-v[1]+u[1]));}return {mid:state.case.motion_id,frames:state.case.frames,panels:state.case.panels.length,error,finite:!($('summary-table').textContent+$('per-case').textContent).match(/NaN|undefined/)};})()");
   assert.equal(r.mid,mid);assert(r.panels>=4);if(complete)assert.equal(r.panels,11);assert(r.finite);assert(r.error<1e-10);pages++;frames+=r.frames;panelFrames+=r.frames*r.panels;maxError=Math.max(maxError,r.error);
  }
  for(const sample of complete?await evaluate('state.live.sampling_seeds'):[20261112,20261113,20261114]){
   await evaluate(`(async()=>{$('case').value=${JSON.stringify(mids[0])};$('mode').value='methods';$('sampling').value=${sample};await loadCase();})()`);
   assert.equal(await evaluate('state.case.panels.length'),5);pages++;
  }
  await evaluate("(async()=>{$('mode').value='repeats';$('arm').value='absolute';$('seed').value=20261012;await loadCase();$('camera').click();state.frame=0;$('play').click();})()");await pause(350);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('review-note').value='browser probe';$('review-note').dispatchEvent(new Event('input'));delete state.notes[noteKey()];localStorage.setItem(KEY,JSON.stringify(state.notes));$('review-note').value='';$('motions').scrollIntoView({block:'start'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'repeated-generations.png'),Buffer.from(png.data,'base64'));
  const lan=await fetch('http://10.21.22.119:8001/static/multimodality-review.html');assert.equal(lan.status,200);assert.equal(errors.length,0);
  const receipt={status:'passed',mode:complete?'completed':'incremental',pages,frames,panelFrames,sources:32,condition_models:320,sampling_options:10,head_top_direction_max_error:maxError,all_metric_tables_finite:true,LAN_HTTP_status:lan.status,model_calls:0,console_errors:errors};
  fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
