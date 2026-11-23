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
  await send('Page.navigate',{url:'http://127.0.0.1:8001/analysis-assets/publication-test-direct-results-20261023-v2/index.html'},session);
  while(!(await evaluate("document.body?.dataset.ready==='true'"))){if(Date.now()>deadline)throw Error('Ready timeout');await pause(60);}
  assert.equal(await evaluate("document.querySelectorAll('#summary tbody tr').length"),6);
  assert.equal(await evaluate("$('seed').options.length"),3);
  assert.equal(await evaluate("document.querySelectorAll('#fid-summary tbody tr').length"),5);
  assert.equal(await evaluate("document.querySelectorAll('#fid-populations tbody tr').length"),27);
  assert.equal(await evaluate("$('sample').options.length"),3);
  assert.equal(await evaluate("document.querySelectorAll('#scatter circle').length"),3072);
  assert.equal(await evaluate("document.querySelectorAll('#sources tbody tr').length"),3072);
  assert.equal(await evaluate("document.querySelectorAll('#effects tbody tr').length"),6);
  assert(!(await evaluate('document.body.textContent')).match(/NaN|undefined/));
  await evaluate("document.getElementById('search').value=data.source_ids[0];draw()");assert.equal(await evaluate("document.querySelectorAll('#sources tbody tr').length"),6);
  await evaluate("document.getElementById('search').value='';draw();document.getElementById('scatter').scrollIntoView({block:'center'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'test-direct-results-v2-scatter.png'),Buffer.from(png.data,'base64'));
  for(const key of ['matching_score','jerk_absolute_m_s3','floor_penetration_mean_proxy_m']){
   await evaluate(`$('y').value=${JSON.stringify(key)};plot()`);
   assert.equal(await evaluate("document.querySelectorAll('#scatter circle').length"),3072);
   assert(await evaluate("Array.from(document.querySelectorAll('#scatter circle')).every(p=>Number.isFinite(Number(p.getAttribute('cx')))&&Number.isFinite(Number(p.getAttribute('cy'))))"));
  }
  await evaluate("document.querySelector('#scatter circle').dispatchEvent(new MouseEvent('click'))");
  assert.equal(await evaluate("document.querySelectorAll('#sources tbody tr').length"),6);
  let motion;const seededMotions=[];
  for(const seed of ['20261012','20261013','20261014'])for(const sample of ['20261112','20261113','20261114']){
   await evaluate(`$('seed').value=${JSON.stringify(seed)};$('sample').value=${JSON.stringify(sample)};$('seed').onchange()`);
   assert.equal(await evaluate("document.querySelectorAll('#scatter circle').length"),3072);
    assert.equal(await evaluate("visibleRows().filter(r=>r.arm==='absolute'||r.arm==='controlnet').every(r=>r.training_seed===Number($('seed').value))"),true);
   assert.equal(await evaluate("document.querySelectorAll('#sources tbody tr').length"),6);
   await evaluate("openMotion(data.source_ids[0])");
   motion=await evaluate(`(()=>{const d=$('motion').contentDocument;return {mid:d.getElementById('case').value,seed:d.getElementById('seed').value,sample:d.getElementById('sampling').value,panels:d.querySelectorAll('#motions canvas').length,availability:d.getElementById('availability').textContent};})()`);
   assert.equal(motion.mid,await evaluate('data.source_ids[0]'));assert.equal(motion.seed,seed);assert.equal(motion.sample,sample);assert.equal(motion.panels,6);assert(motion.availability.includes('未认证'));
   seededMotions.push(motion);
   await evaluate("document.documentElement.style.scrollBehavior='auto';document.querySelector('#motion-wrap').scrollIntoView({block:'start',behavior:'instant'})");await pause(200);
   const screenshot=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'test-direct-results-v2-linked-motion-'+seed+'-'+sample+'.png'),Buffer.from(screenshot.data,'base64'));
  }
  assert.equal(errors.length,0);const receipt={status:'passed',summary_rows:6,all_source_points:3072,source_rows:3072,sources:512,paired_effect_rows:6,metric_axes_checked:3,linked_motions:seededMotions,training_seeds:3,sampling_repeats:3,FID_population_rows:27,FID_summary_rows:5,archived_rows:14336,finite_tables:true,source_search:true,console_errors:errors,model_calls:0};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
