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

  await send('Page.navigate',{url:'http://127.0.0.1:8011/'},session);
  const stop=Date.now()+90000;while(!(await evaluate("document.querySelector('#start')!=null"))){if(Date.now()>stop)throw Error('load');await pause(100);}
  await evaluate("$('pid').value='ui_smoke';$('cond').value='text';$('len').value=40;$('task').value='A';$('start').click();$('caption').value='a person takes a step forward.';$('caption').dispatchEvent(new Event('change'));$('gen').click()");
  while(!(await evaluate("runs.length===2"))){if(Date.now()>stop||errors.length)throw Error(JSON.stringify(errors));await pause(250);}
  await evaluate("$('choice').selectedIndex=1;$('choice').dispatchEvent(new Event('change'));$('pick').click()");
  const logged=await evaluate("events");assert.equal(logged.at(-1).event,'finish');assert.equal(logged.at(-1).seed,20261113);
  fs.writeFileSync(path.join(out,'synthetic_ui_smoke.jsonl'),logged.map(e=>JSON.stringify(e)).join('\n')+'\n');
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/tochi-amplitude-20261120.html'},session);
  while(!(await evaluate("typeof data!=='undefined' && data.length===2 && !!data[1].ctx"))){if(Date.now()>stop||errors.length)throw Error('Amplitude page '+JSON.stringify(errors));await pause(150);}
  const views=await evaluate("(async()=>{const mids=[...el('mid').options].map(x=>x.value);for(const id of mids){el('mid').value=id;await load();if(data[0].motion.length!==data[1].motion.length)throw Error(id);}return mids;})()");assert.equal(views.length,4);
  await evaluate("el('play').click()");await pause(250);assert(await evaluate("frame>0"));
  const receipt={status:'passed',actual_candidate_count:2,selected_seed:20261113,amplitude_views:views,console_errors:errors};fs.writeFileSync(path.join(out,'receipt.json'),JSON.stringify(receipt));console.log(receipt);
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
