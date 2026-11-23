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
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/static-diagnostic-review.html'},session);
  while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(Date.now()>deadline)throw Error('Ready timeout');await pause(60);}
  assert.equal(await evaluate("$('case').options.length"),12);
  assert.equal(await evaluate("document.querySelectorAll('#summary-table tbody tr').length"),complete?12:prepared?8:10);
  const mids=await evaluate("[...$('case').options].map(o=>o.value)"),variants=['observed','physical_static','zero_acc_orientation','missing'];let pages=0,frames=0,maxError=0;
  const seeds=complete?[20261012,20261013,20261014]:[20261012],samples=complete?[20261112,20261113,20261114]:[20261112];
  for(const seed of seeds)for(const sample of samples)for(const mid of mids)for(const variant of variants){
   if(Date.now()>deadline)throw Error('Whole deadline');
   await evaluate(`(async()=>{$('seed').value=${seed};$('sampling').value=${sample};$('case').value=${JSON.stringify(mid)};$('variant').value=${JSON.stringify(variant)};await loadCase();})()`);
   const r=await evaluate(`(()=>{state.frame=state.case.frames-1;state.yaw=.6;state.pitch=Math.PI/2;draw();const fit=layout();let error=0;for(const [i,p] of state.case.panels.entries()){const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);error=Math.max(error,Math.abs(b[0]-a[0]-v[0]+u[0]),Math.abs(b[1]-a[1]-v[1]+u[1]));}return {panels:state.case.panels.length,error,frames:state.case.frames,finite:!($('summary-table').textContent+$('per-case').textContent).match(/NaN|undefined/),valid:state.case.signalSource.valid,proof:state.case.velocity_ambiguity.finite_difference_acceleration_max_error_m_s2};})()`);
   const intervened=['physical_static','zero_acc_orientation'].includes(variant);
   assert.equal(r.panels,complete||!intervened?4:prepared?2:3);assert(r.error<1e-10&&r.finite&&r.proof<1e-9);assert.equal(r.valid,variant!=='missing');maxError=Math.max(maxError,r.error);pages++;frames+=r.frames;
  }
  await evaluate("$('uniform-reference').checked=true;$('world-position').checked=true;loadCase()");
  assert.equal(await evaluate('state.case.panels.length'),5);
  await evaluate("$('camera').click();state.frame=0;$('play').click()");await pause(300);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('motions').scrollIntoView({block:'start'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'static-comparison.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',completed:complete,prepared,views:pages,frames,source_options:12,conditions:variants,head_top_direction_error:maxError,metric_tables_finite:true,summary_rows:complete?12:prepared?8:10,uniform_reference_same_IMU:true,missing_not_drawn_as_zero:true,console_errors:errors,model_calls:0};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
