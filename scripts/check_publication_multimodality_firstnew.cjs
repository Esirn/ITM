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
  await evaluate("(async()=>{$('case').value='000382';$('arm').value='MDM';$('mode').value='repeats';await loadCase();})()");
  const actual=await evaluate("state.case.panels.filter(p=>p.page&&!p.page.reused).map(p=>({sample:p.sample,mid:p.page.motion_id,head:p.metrics.observed_relative_position_mean_m,velocity:p.metrics.observed_relative_velocity_RMSE_m_s,source:p.page.source}))");
  assert(actual.some(p=>p.sample===20261115&&p.mid==='000382'&&Number.isFinite(p.head)&&Number.isFinite(p.velocity)));
  await evaluate("state.frame=Math.floor(state.case.frames/2);draw();$('motion-4').scrollIntoView({block:'center'});");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'first-new-generation.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',first_new_source:'000382',sampling_seed:20261115,panels:await evaluate('state.case.panels.length'),actual,metric_tables_finite:true,model_calls:0,console_errors:errors};
  fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
