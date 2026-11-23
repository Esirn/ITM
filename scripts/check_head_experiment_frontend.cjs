// Real Chromium/CDP review: no npm dependencies, generation calls, or external pages.
const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const output=path.resolve(process.argv[2]);fs.mkdirSync(output,{recursive:true});
const chrome='/home/a200/.cache/ms-playwright/chromium_headless_shell-1161/chrome-linux/headless_shell';
const base='http://127.0.0.1:8001';
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
(async()=>{
 const processChrome=spawn(chrome,['--no-sandbox','--disable-gpu','--remote-debugging-port=0',`--user-data-dir=${output}/chrome-profile`,'about:blank'],{stdio:['ignore','ignore','pipe']});
 let websocket;const errors=[];
 const deadline=Date.now()+90000;
 try{
  const debuggerURL=await new Promise((resolve,reject)=>{let stderr='';const timeout=setTimeout(()=>reject(Error('Chrome startup timeout')),15000);processChrome.stderr.on('data',chunk=>{stderr+=chunk;const match=stderr.match(/DevTools listening on (ws:\/\/\S+)/);if(match){clearTimeout(timeout);resolve(match[1]);}});processChrome.on('exit',code=>reject(Error('Chrome exited '+code+' '+stderr)));});
  websocket=new WebSocket(debuggerURL);await new Promise((resolve,reject)=>{websocket.onopen=resolve;websocket.onerror=reject;});
  let sequence=0;const pending=new Map();
  websocket.onmessage=event=>{const data=JSON.parse(event.data);if(data.id){const item=pending.get(data.id);if(!item)return;pending.delete(data.id);clearTimeout(item.timeout);data.error?item.reject(Error(JSON.stringify(data.error))):item.resolve(data.result);}else if(data.method==='Runtime.exceptionThrown')errors.push(data.params.exceptionDetails);};
  const send=(method,params={},sessionId)=>new Promise((resolve,reject)=>{const id=++sequence,timeout=setTimeout(()=>{pending.delete(id);reject(Error('CDP timeout '+method));},15000);pending.set(id,{resolve,reject,timeout});websocket.send(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})}));});
  const target=await send('Target.createTarget',{url:'about:blank'}),attached=await send('Target.attachToTarget',{targetId:target.targetId,flatten:true});const session=attached.sessionId;
  await send('Page.enable',{},session);await send('Runtime.enable',{},session);await send('Emulation.setDeviceMetricsOverride',{width:1560,height:1150,deviceScaleFactor:1,mobile:false},session);
  const evaluate=async expression=>{const result=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},session);if(result.exceptionDetails)throw Error(JSON.stringify(result.exceptionDetails));return result.result.value;};
  const waitFor=async expression=>{while(Date.now()<deadline){if(await evaluate(expression))return;await pause(60);}throw Error('Review deadline: '+expression);};
  await send('Page.navigate',{url:base+'/static/experiment-review.html'},session);
  await waitFor("document.body?.dataset.ready==='true'");
  const steps=await (await fetch(base+'/api/analysis')).json();assert.equal(steps.length,2);
  let checked=0,allFrames=0;
  for(const step of steps){
   await evaluate(`(async()=>{$('step').value=${JSON.stringify(step.id)};await loadStep();})()`);
   const ids=await evaluate('state.step.cases.map(r=>r.motion_id)');assert.equal(ids.length,32);
   for(const id of ids){
    await evaluate(`(async()=>{$('case').value=${JSON.stringify(id)};await loadCase();})()`);
    assert.equal(await evaluate("document.querySelectorAll('#motions canvas').length"),5);
    assert(!(await evaluate("$('aggregate').textContent+$('per-case').textContent")).match(/NaN|undefined/));
    const result=await evaluate("(()=>{for(let f=0;f<state.case.frames;f++){state.frame=f;draw();}return state.case.frames})()");allFrames+=result;checked++;
   }
   await evaluate("state.frame=0;draw();$('play').click()");await pause(160);assert(await evaluate('state.frame>0'));await evaluate("$('play').click()");
   await evaluate("$('frame').value=state.case.frames-1;$('frame').dispatchEvent(new Event('input'))");assert(await evaluate('state.frame===state.case.frames-1'));
   await evaluate("$('camera').click()");const before=await evaluate('state.yaw');const box=await evaluate("(()=>{const r=$('motion-0').getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+70}})()");
   await send('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...box},session);await send('Input.dispatchMouseEvent',{type:'mouseMoved',button:'left',buttons:1,x:box.x+30,y:box.y},session);await send('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,x:box.x+30,y:box.y},session);assert.notEqual(await evaluate('state.yaw'),before);
   await evaluate("$('camera').click();state.frame=0;draw()");
   const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true},session);fs.writeFileSync(path.join(output,step.id+'.png'),Buffer.from(png.data,'base64'));
  }
  for(const id of ['000382','000433','001522','006982']){
   await evaluate(`(async()=>{$('case').value=${JSON.stringify(id)};await loadCase();})()`);
   await evaluate('state.frame=Math.floor(state.case.frames/2);draw()');const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true},session);fs.writeFileSync(path.join(output,id+'-mid.png'),Buffer.from(png.data,'base64'));
  }
  await evaluate("(async()=>{$('case').value='001539';await loadCase();$('world-position').checked=true;$('world-position').dispatchEvent(new Event('change'));state.frame=state.case.frames-1;draw();})()");
  const front=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true},session);fs.writeFileSync(path.join(output,'001539-world-front.png'),Buffer.from(front.data,'base64'));
  await evaluate("$('top-view').click();$('drift-diagnosis').open=true");
  assert(await evaluate('Math.abs(state.pitch-Math.PI/2)<1e-12'));
  const bodyBounds=await evaluate("(()=>{const fit=layout(),values=state.case.panels.flatMap(p=>p.motion.flatMap(pose=>pose.map(v=>100+fit.body.point(geometry.project(v,state.yaw,state.pitch))[1])));return {min:Math.min(...values),max:Math.max(...values)};})()");assert(bodyBounds.min>94&&bodyBounds.max<280);
  const consistency=await evaluate("(()=>{const fit=layout();return state.case.panels.map((p,i)=>{const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);return Math.max(Math.abs((b[0]-a[0])-(v[0]-u[0])),Math.abs((b[1]-a[1])-(v[1]-u[1])));});})()");assert(Math.max(...consistency)<1e-10);
  assert(!(await evaluate("$('drift-diagnosis').hidden")));assert((await evaluate("$('drift-table').textContent")).includes('1.9327'));
  const top=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true},session);fs.writeFileSync(path.join(output,'001539-world-top.png'),Buffer.from(top.data,'base64'));
  const LAN=await fetch('http://10.21.22.119:8001/static/experiment-review.html');assert.equal(LAN.status,200);
  assert.equal(errors.length,0);const result={status:'passed',browser:'Real Chromium via CDP',steps:steps.length,source_pages:checked,all_frame_renders:allFrames,panel_frame_renders:allFrames*5,synchronized_rotation:true,playback:true,last_frame:true,finite_numeric_tables:true,head_trajectory_joint:15,top_view_direction_max_error:Math.max(...consistency),world_position_toggle:true,body_separate_from_inset:bodyBounds,diagnostic_001539:true,LAN_HTTP_status:LAN.status,console_errors:errors,new_generation_calls:0};fs.writeFileSync(path.join(output,'browser_check.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
 }finally{websocket?.close();processChrome.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
