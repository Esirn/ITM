// Check actual incremental/completed data in a real browser, without model calls.
const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const out=path.resolve(process.argv[2]),stage=process.argv[process.argv.indexOf('--stage')+1],complete=stage==='full';fs.mkdirSync(out,{recursive:false});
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
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/sensor-results-review.html?stage='+stage},session);
  while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(Date.now()>deadline)throw Error('Page ready timeout');await pause(60);}
  assert.equal(await evaluate("$('case').options.length"),complete?157:4);assert.equal(await evaluate("document.querySelectorAll('#summary-table tbody tr').length"),4);assert.deepEqual(await evaluate("Object.keys(state.live.summary)"),['MDM','head','wrists','head_wrists']);
  const mids=await evaluate("[...$('case').options].map(o=>o.value)"),seeds=await evaluate("[...$('seed').options].map(o=>Number(o.value))");let pages=0,frames=0,maxError=0;
  const views=complete?mids.map(mid=>[seeds[0],20261112,mid]):seeds.flatMap(seed=>mids.map(mid=>[seed,0,mid]));
  if(complete)for(const seed of seeds)for(const sample of [20261112,20261113,20261114])for(const mid of ['001539','002137','014437','012696'])if(seed!==seeds[0]||sample!==20261112)views.push([seed,sample,mid]);
  for(const [seed,sample,mid] of views){
   if(Date.now()>deadline)throw Error('Whole browser deadline');
   await evaluate(`(async()=>{$('seed').value=${seed};if(STAGE==='full')$('sampling').value=${sample};else await loadPoint();$('case').value=${JSON.stringify(mid)};await loadCase();})()`);
   for(const joint of [15,20,21]){const r=await evaluate(`(()=>{$('joint').value=${joint};state.frame=state.case.frames-1;state.yaw=.6;state.pitch=Math.PI/2;draw();const fit=layout();let error=0;for(const [i,p] of state.case.panels.entries()){const a=geometry.project(p.motion[0][${joint}],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[${joint}],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);error=Math.max(error,Math.abs(b[0]-a[0]-v[0]+u[0]),Math.abs(b[1]-a[1]-v[1]+u[1]));}return {panels:state.case.panels.length,error,frames:state.case.frames,finite:!($('summary-table').textContent+$('per-case').textContent).match(/NaN|undefined/),accel:selectedAcceleration().length};})()`);
    assert.equal(r.panels,complete||stage==='formal'?5:4);assert(r.error<1e-10&&r.finite);assert.equal(r.accel,r.frames);maxError=Math.max(maxError,r.error);pages++;frames+=r.frames;
   }
  }
  await evaluate("$('joint').value=15;$('camera').click();state.frame=0;$('play').click()");await pause(300);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('motions').scrollIntoView({block:'start'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'sensor-comparison.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',stage,views:views.length,sensor_views:pages,frames,source_options:complete?157:4,head_wrist_top_direction_error:maxError,metric_tables_finite:true,summary_methods:['MDM','head','wrists','head_wrists'],summary_rows:4,console_errors:errors,model_calls:0};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
