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
  await send('Page.navigate',{url:'http://127.0.0.1:8001/analysis-assets/publication-test-main-first-results-20261021-v1/index.html'},session);
  while(!(await evaluate("document.body?.dataset.ready==='true'"))){if(Date.now()>deadline)throw Error('Ready timeout');await pause(60);}
  assert.equal(await evaluate("document.querySelectorAll('#summary tbody tr').length"),4);
  assert.equal(await evaluate("document.querySelectorAll('#scatter circle').length"),128);
  assert.equal(await evaluate("document.querySelectorAll('#source-table tbody tr').length"),128);
  assert(!(await evaluate('document.body.textContent')).match(/NaN|undefined/));
  await evaluate("document.getElementById('search').value=data.source_ids[0];draw()");assert.equal(await evaluate("document.querySelectorAll('#source-table tbody tr').length"),4);
  await evaluate("document.getElementById('search').value='';draw();document.getElementById('scatter').scrollIntoView({block:'center'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'test-first-scatter.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',summary_rows:4,all_source_points:128,source_rows:128,sources:32,finite_tables:true,source_search:true,console_errors:errors,model_calls:0};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
