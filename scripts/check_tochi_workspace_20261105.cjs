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

  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/tochi-current-20261105.html'},session);
  const ready=async seed=>{const stop=Date.now()+30000;while(!(await evaluate(`(()=>{const f=document.getElementById('viewer');return f?.src.includes('job='+${JSON.stringify(seed)}+'-20261112')&&f.contentDocument?.body?.dataset.caseReady==='true'&&f.contentDocument?.getElementById('availability')?.textContent.includes(${JSON.stringify(seed)});})()`))){if(Date.now()>stop)throw Error('Workspace iframe timeout '+JSON.stringify(await evaluate("(()=>{const f=document.getElementById('viewer');return {page:document.body?.innerText.slice(0,1000),url:f?.src,childReady:f?.contentDocument?.body?.dataset,childText:f?.contentDocument?.body?.innerText.slice(0,1300)};})()")));await pause(100);}};
  await ready('20261012');
  const groups=[];
  for(const seed of ['20261012','20261013','20261014']){
   await evaluate(`document.getElementById('seed').value=${JSON.stringify(seed)};document.getElementById('open').click();`);await ready(seed);
   const r=await evaluate(`(()=>{const d=document.getElementById('viewer').contentDocument;return {mode:d.getElementById('mode').value,panels:d.querySelectorAll('#motions .motion').length,labels:Array.from(d.querySelectorAll('#motions strong')).map(p=>p.textContent),availability:d.getElementById('availability').textContent,mainStatus:document.getElementById('status').textContent,error:document.getElementById('failure').textContent};})()`);
   assert.equal(r.mode,'full');assert.equal(r.panels,4);assert.equal(r.error,'');assert(r.availability.includes(seed)&&r.availability.includes('20261112'));groups.push({seed,...r});
  }
  await pause(300);assert.equal(errors.length,0);
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'workspace.png'),Buffer.from(png.data,'base64'));
  const receipt={status:'passed',groups:groups,default_model_output:true,console_errors:errors};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
