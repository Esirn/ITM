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

  const expected=JSON.parse(fs.readFileSync(path.join(path.dirname(out),'expectations.json'),'utf8')),base=arg('--base','http://127.0.0.1:8004');
  const inside=expression=>evaluate(`document.querySelector('#player').contentWindow.eval(${JSON.stringify(expression)})`);
  async function ready(id){const stop=Date.now()+60000;while(!(await evaluate(`document.body?.dataset.ready==='true'${id?' && document.body.dataset.record==='+JSON.stringify(id):''}`))){if(errors.length)throw Error(JSON.stringify(errors));if(Date.now()>stop)throw Error('Directory/iframe startup timeout '+id);await pause(100);}}
  async function select(id){await evaluate(`document.querySelector('#record').value=${JSON.stringify(id)};document.querySelector('#record').dispatchEvent(new Event('change'))`);await ready(id);assert.equal(await inside('WIT_REVIEW.D.id'),id);}
  await send('Page.navigate',{url:base+'/'},session);await ready();
  const ids=await evaluate("Array.from(document.querySelector('#record').options).map(o=>o.value)");for(const r of expected.records)assert(ids.includes(r.id));
  assert.equal(await evaluate("document.body.dataset.record"),expected.records[0].id);
  let matrixError=0,relativeError=0,positionError=0,samples=0;
  for(const record of expected.records){
    await select(record.id);const initial=await inside('({id:D.id,frames:D.t.length,hz:D.actual_sample_hz,start:state.start,end:state.end})');assert.equal(initial.frames,record.summary.frames);assert(Math.abs(initial.hz-record.summary.actual_sample_hz)<1e-10);assert.deepEqual([initial.start,initial.end],record.default_focus);
    await inside("$('window').value='all';$('window').dispatchEvent(new Event('change'))");
    for(const item of record.samples){const got=await inside(`(()=>{WIT_REVIEW.seek(${item.seconds});return {r:WIT_REVIEW.matrix(WIT_REVIEW.quaternionAt(state.seconds)),relative:WIT_REVIEW.matrix(WIT_REVIEW.quaternionAt(state.seconds,true)),finite:!document.body.innerText.match(/NaN|undefined|Infinity/)};})()`);assert(got.finite);for(let i=0;i<3;i++)for(let j=0;j<3;j++){matrixError=Math.max(matrixError,Math.abs(got.r[i][j]-item.matrix[i][j]));relativeError=Math.max(relativeError,Math.abs(got.relative[i][j]-item.relative_matrix[i][j]));}samples++;}
    const p=await inside(`(()=>{WIT_REVIEW.seek(${record.position_time});return WIT_REVIEW.currentPosition('anchored')})()`);for(let k=0;k<3;k++)positionError=Math.max(positionError,Math.abs(p[k]-record.position[k]));
    await inside("$('compare-csv').checked=true;$('compare-csv').dispatchEvent(new Event('change'))");assert.equal(await inside("compared(D.e,D.csv.e,['Roll','Pitch','Yaw']).length"),6);
  }
  assert(matrixError<2e-8&&relativeError<2e-8&&positionError<2e-8);
  const latest=expected.records[0];await select(latest.id);
  await inside("$('time-input').value='00:20';$('go').click();$('previous').click()");assert(Math.abs(await inside('state.seconds')-19.9)<1e-9);await inside("$('next').click()");assert.equal(await inside('state.seconds'),20);
  const missing=await inside("(()=>{WIT_REVIEW.seek(D.t.at(-1));return {csv:D.csv.a.at(-1),frames:D.csv_meta.same_clock_matched_BIN_frames,aligned:D.csv_meta.complete_aligned_BIN_frames};})()");assert.deepEqual(missing.csv,[null,null,null]);assert.equal(missing.frames,260);assert.equal(missing.aligned,259);
  await inside("$('speed').value='2';WIT_REVIEW.seek(13);$('play').click()");await pause(350);assert(await inside('state.seconds>13'));await inside("$('play').click()");
  const generation=await evaluate('WIT_DIRECTORY.state.generation');await evaluate("document.querySelector('#refresh').click()");const stop=Date.now()+30000;while(!(await evaluate('WIT_DIRECTORY.state.generation>'+generation))){if(Date.now()>stop)throw Error('Refresh did not reload catalog');await pause(100);}await ready(latest.id);
  await evaluate(`(()=>{const s=document.querySelector('#record');s.value=${JSON.stringify(expected.records[1].id)};s.dispatchEvent(new Event('change'));s.value=${JSON.stringify(latest.id)};s.dispatchEvent(new Event('change'));})()`);await ready(latest.id);assert.equal(await inside('D.id'),latest.id);
  await inside(`WIT_REVIEW.seek(${latest.large_rotation_seconds});WIT_REVIEW.render()`);await evaluate('window.scrollTo(0,0)');
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'directory-latest-record.png'),Buffer.from(png.data,'base64'));
  await send('Page.navigate',{url:base+'/173826710/player.html'},session);await ready('20261106T173826710');assert((await evaluate('location.search')).includes('20261106T173826710'));
  await send('Page.navigate',{url:base+'/player.html?record='+latest.id},session);await ready(latest.id);
  const bad=await evaluate("fetch('/api/recordings/invalid').then(r=>({status:r.status}))");assert.equal(bad.status,422);
  assert.equal(errors.length,0);const receipt={status:'passed',base,recordings:expected.records.map(r=>r.id),recording_switches_verified:3,scipy_rotation_samples:samples,rotation_matrix_max_error:matrixError,relative_rotation_max_error:relativeError,position_display_max_error_m:positionError,CSV_capture_boundaries_matched_by_time:true,missing_CSV_frames_rendered_as_gaps:true,per_record_sampling_rates_verified:true,refresh_directory_passed:true,rapid_selection_passed:true,old_entry_links_supported:true,playback_and_frame_steps_passed:true,console_errors:errors,position_accuracy_certified:false};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
