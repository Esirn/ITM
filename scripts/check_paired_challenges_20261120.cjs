const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const out=path.resolve(process.argv[2]);fs.mkdirSync(path.dirname(out),{recursive:true});fs.mkdirSync(out,{recursive:false});const pause=ms=>new Promise(r=>setTimeout(r,ms)),arg=(key,fallback)=>process.argv.includes(key)?process.argv[process.argv.indexOf(key)+1]:fallback;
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

  const replication=process.argv.includes('--patent-feedback');
  const page='http://127.0.0.1:8001/static/paired-challenges-20261120.html';
  await send('Page.navigate',{url:replication?page+'?run=patent-feedback':page},session);
  const stop=Date.now()+25000;
  while(!(await evaluate("typeof panels!=='undefined' && panels.length>=2"))){if(errors.length||Date.now()>stop)throw Error(JSON.stringify(errors));await pause(150);}
  const receipts=[];
  for(const group of (replication?['native']:['native','wave','conflict'])){
   const count=await evaluate(`(async()=>{$('group').value='${group}';await choose();return panels.length})()`);
   const info=await evaluate(`(()=>{let maxError=0;for(const p of panels.slice(1)){const c=p.sensor_curves.head, errors=c.error.filter((v,i)=>c.valid[i]);const rms=Math.sqrt(errors.reduce((s,x)=>s+x*x,0)/errors.length);maxError=Math.max(maxError,Math.abs(rms-p.metrics.head_acceleration_RMSE_m_s2));}return {count:panels.length,maxError};})()`);
   assert(info.maxError<1e-7);receipts.push({group,...info});
   await evaluate("$('play').click()");await pause(250);assert(await evaluate('frame>0'));await evaluate("$('play').click()");
  }
  if(replication){
   assert.equal(receipts[0].count,5);
   assert((await evaluate("document.getElementById('status').textContent")).includes('全队列预计剩余'));
   assert(await evaluate("document.getElementById('mid').options.length>=8"));
   if(await evaluate("live.progress.finished>128")){
    assert(await evaluate("document.getElementById('stage32-result').textContent.includes('新增 24 条')"));
    assert(await evaluate("document.getElementById('correction-result').querySelectorAll('tr').length===4"));
   }
  }
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);
  fs.writeFileSync(path.join(out,'comparison.png'),Buffer.from(png.data,'base64'));assert.equal(errors.length,0);
  fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipts));console.log(receipts);
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
