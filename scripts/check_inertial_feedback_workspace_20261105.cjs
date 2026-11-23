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


  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/inertial-feedback-replication-20261105.html'},session);
  const ready=async seed=>{const stop=Date.now()+45000;while(!(await evaluate(`(()=>{const f=document.getElementById('viewer'),d=f?.contentDocument;return d?.body?.dataset.caseReady==='true'&&d.getElementById('availability')?.textContent.includes('训练'+${JSON.stringify(seed)});})()`))){if(errors.length)throw Error(JSON.stringify(errors));if(Date.now()>stop)throw Error('Replication workspace timeout');await pause(100);}};
  await ready('20261012');const rows=[];
  for(const seed of ['20261012','20261013']){
   if(seed!=='20261012')await evaluate(`document.getElementById('seed').value=${JSON.stringify(seed)};document.getElementById('open').click()`);await ready(seed);
   const r=await evaluate(`(()=>{const d=document.getElementById('viewer').contentDocument;return {panels:d.querySelectorAll('#motions .motion').length,availability:d.getElementById('availability').textContent,caption:d.getElementById('caption').textContent,error:document.getElementById('failure').textContent,mainStatus:document.getElementById('status').textContent};})()`);
   assert(r.panels>=3&&r.error===''&&r.availability.includes(seed));rows.push({seed,...r});
  }
  await pause(200);assert.equal(errors.length,0);const receipt={status:'passed',groups:rows,model_outputs_visible:true,console_errors:errors};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
