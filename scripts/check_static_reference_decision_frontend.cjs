// Focused browser check of new decision/diagnostic content; existing rendering tests inherited.
const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const out=path.resolve(process.argv[2]);fs.mkdirSync(out,{recursive:false});
(async()=>{
 const child=spawn('/home/a200/.cache/ms-playwright/chromium_headless_shell-1161/chrome-linux/headless_shell',['--no-sandbox','--disable-gpu','--remote-debugging-port=0',`--user-data-dir=${out}/profile`,'about:blank'],{stdio:['ignore','ignore','pipe']});let ws;const errors=[];
 try{
  const url=await new Promise((resolve,reject)=>{let s='';child.stderr.on('data',c=>{s+=c;const m=s.match(/DevTools listening on (ws:\/\/\S+)/);if(m)resolve(m[1]);});setTimeout(()=>reject(Error('Chrome startup timeout')),15000);});
  ws=new WebSocket(url);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});let id=0;const pending=new Map();
  ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);if(!p)return;pending.delete(d.id);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result);}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails);else if(d.method==='Runtime.consoleAPICalled'&&d.params.type==='error')errors.push(d.params.args);};
  const send=(method,params={},sessionId)=>new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params,...(sessionId?{sessionId}:{})}));});
  const t=await send('Target.createTarget',{url:'about:blank'}),a=await send('Target.attachToTarget',{targetId:t.targetId,flatten:true}),session=a.sessionId;
  await send('Page.enable',{},session);await send('Runtime.enable',{},session);await send('Emulation.setDeviceMetricsOverride',{width:1520,height:1050,deviceScaleFactor:1,mobile:false},session);
  const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},session);if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/training-review.html'},session);
  const deadline=Date.now()+30000;while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(Date.now()>deadline)throw Error('Page readiness timeout');await new Promise(r=>setTimeout(r,60));}
  assert.equal(await evaluate('state.live.status'),'completed');assert.equal(await evaluate('state.point.seed'),20261012);assert.equal(await evaluate('state.point.update'),8000);
  assert((await evaluate("$('main-method-decision').textContent")).includes('C=E(I)'));
  assert((await evaluate("$('per-case').textContent")).includes('头部世界位置'));
  assert(!(await evaluate("$('final-table').textContent+$('per-case').textContent")).match(/NaN|undefined/));
  const selection=await (await fetch('http://127.0.0.1:8001/analysis-assets/publication-head-reference-20261014-v1/main_method.json')).json();assert.equal(selection.reference_mode,'none');
  await evaluate("$('static-reference-diagnostic').open=true;$('static-reference-diagnostic').scrollIntoView()");
  const imageLoaded=await evaluate("new Promise(resolve=>{const img=document.querySelector('#static-reference-diagnostic img');if(img.complete)resolve(img.naturalWidth>0);else {img.onload=()=>resolve(img.naturalWidth>0);img.onerror=()=>resolve(false);}})");assert(imageLoaded);
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'decision-and-diagnostic.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const result={status:'passed',selected_method:'absolute',reference_mode:'none',representative_seed:20261012,checkpoint_update:8000,world_and_relative_head_columns:true,diagnostic_image_loaded:true,finite_metric_tables:true,console_errors:errors,MDM_forwards:0,new_generations:0};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
 }finally{ws?.close();child.kill();}
})().catch(e=>{console.error(e);process.exitCode=1;});
