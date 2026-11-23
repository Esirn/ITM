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

  const expected=JSON.parse(fs.readFileSync(path.join(path.dirname(out),'browser_expectations.json'),'utf8'));
  await send('Page.navigate',{url:'http://127.0.0.1:8003/173826710/player.html'},session);
  const stop=Date.now()+30000;while(!(await evaluate("document.body?.dataset.ready==='true'"))){if(errors.length)throw Error(JSON.stringify(errors));if(Date.now()>stop)throw Error('Full player startup timeout');await pause(100);}
  const initial=await evaluate("({hz:WIT_REVIEW.D.actual_sample_hz,frames:WIT_REVIEW.D.t.length,start:WIT_REVIEW.state.start,end:WIT_REVIEW.state.end,selected:$('window').value,trajectory:$('trajectory').value})");assert(Math.abs(initial.hz-10)<1e-10);assert.equal(initial.frames,314);assert.equal(initial.start,0);assert.equal(initial.end,31.3);assert.equal(initial.selected,'all');assert.equal(initial.trajectory,'anchored');
  let matrixError=0,relativeError=0;
  for(const item of expected.samples){
    const result=await evaluate(`(()=>{WIT_REVIEW.seek(${item.seconds});const W=WIT_REVIEW;return {matrix:W.matrix(W.quaternionAt(W.state.seconds,false)),relative:W.matrix(W.quaternionAt(W.state.seconds,true)),seconds:W.state.seconds,finite:!document.body.innerText.match(/NaN|undefined|Infinity/)};})()`);
    assert(Math.abs(result.seconds-item.seconds)<1e-10);assert(result.finite);
    for(let i=0;i<3;i++)for(let j=0;j<3;j++){matrixError=Math.max(matrixError,Math.abs(result.matrix[i][j]-item.matrix[i][j]));relativeError=Math.max(relativeError,Math.abs(result.relative[i][j]-item.relative_matrix[i][j]));}
  }
  assert(matrixError<2e-8&&relativeError<2e-8);
  await evaluate("$('time-input').value='00:20';$('go').click()");assert.equal(await evaluate('WIT_REVIEW.state.seconds'),20);assert.equal(await evaluate('WIT_REVIEW.nearest(WIT_REVIEW.state.seconds)'),200);
  await evaluate("$('previous').click()");assert(Math.abs(await evaluate('WIT_REVIEW.state.seconds')-19.9)<1e-9);await evaluate("$('next').click()");assert.equal(await evaluate('WIT_REVIEW.state.seconds'),20);
  const before=await evaluate('WIT_REVIEW.matrix(WIT_REVIEW.quaternionAt(20))');await evaluate("$('compare-csv').checked=true;$('compare-csv').dispatchEvent(new Event('change'))");assert.equal(await evaluate("compared(D.e,D.csv.e,['Roll','Pitch','Yaw']).length"),6);assert.deepEqual(await evaluate('WIT_REVIEW.matrix(WIT_REVIEW.quaternionAt(20))'),before);
  let positionError=0;for(const [mode,wanted] of Object.entries(expected.positions_at20)){
    const got=await evaluate(`(()=>{$('trajectory').value=${JSON.stringify(mode)};$('trajectory').dispatchEvent(new Event('change'));return WIT_REVIEW.currentPosition(${JSON.stringify(mode)});})()`);
    for(let k=0;k<3;k++)positionError=Math.max(positionError,Math.abs(got[k]-wanted[k]));
  }assert(positionError<1e-8);
  await evaluate("$('angles').scrollIntoView({block:'center'})");const r=await evaluate("$('angles').getBoundingClientRect().toJSON()");const x=r.x+r.width*(53+(590-53)*.25)/610,y=r.y+r.height*.5;
  await send('Input.dispatchMouseEvent',{type:'mousePressed',x,y,button:'left',clickCount:1},session);await send('Input.dispatchMouseEvent',{type:'mouseReleased',x,y,button:'left',clickCount:1},session);
  const curveError=Math.abs(await evaluate('WIT_REVIEW.state.seconds')-31.3*.25),curveTolerance=31.3/(r.width*(590-53)/610)+1e-6;assert(curveError<=curveTolerance);
  await evaluate("$('window').value='motion';$('window').dispatchEvent(new Event('change'))");assert.equal(await evaluate('WIT_REVIEW.state.start'),16);assert.equal(await evaluate('WIT_REVIEW.state.end'),25);
  await evaluate("$('time-input').value='00:05';$('go').click()");assert.equal(await evaluate('WIT_REVIEW.state.start'),0);assert.equal(await evaluate('WIT_REVIEW.state.seconds'),5);
  await evaluate("$('relative').checked=true;$('relative').dispatchEvent(new Event('change'));WIT_REVIEW.seek(0)");const q=await evaluate('WIT_REVIEW.quaternionAt(0,true)');assert(Math.hypot(...q.slice(0,3))<1e-8);
  await evaluate("$('relative').checked=false;$('trajectory').value='anchored';$('speed').value='2';WIT_REVIEW.seek(17);$('play').click()");await pause(350);assert(await evaluate('WIT_REVIEW.state.seconds>17'));await evaluate("$('play').click()");
  await evaluate(`WIT_REVIEW.seek(${expected.large_rotation_seconds});WIT_REVIEW.render();window.scrollTo(0,0)`);
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'full-record-player.png'),Buffer.from(png.data,'base64'));
  await evaluate("$('acc-kind').value='world';$('acc-kind').dispatchEvent(new Event('change'));$('angles').scrollIntoView({block:'start'})");const signals=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'bin-csv-overlay.png'),Buffer.from(signals.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',samples:initial.frames,actual_sample_hz:initial.hz,default_full_interval:[initial.start,initial.end],rotation_matrix_max_error:matrixError,relative_rotation_max_error:relativeError,rotation_test_times:expected.samples.length,position_interpolation_max_error_m:positionError,CSV_overlay_does_not_change_BIN_pose:true,seek_and_step_and_curve_click_passed:true,curve_seek_error_seconds:curveError,one_pixel_time_tolerance_seconds:curveTolerance,playback_advanced:true,console_errors:errors,position_accuracy_certified:false};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
