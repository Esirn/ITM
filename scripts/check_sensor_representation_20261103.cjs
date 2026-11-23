const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const out=path.resolve(process.argv[2]);fs.mkdirSync(out,{recursive:false});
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

  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/sensor-representation-20261103.html'},session);
  while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(errors.length)throw Error(JSON.stringify(errors));if(Date.now()>deadline)throw Error('Initialization timeout');await pause(60);}
  const mids=await evaluate('state.live.examples.map(e=>e.motion_id)');assert.equal(mids.length,8);let views=0,maxDirection=0,maxAcceleration=0;
  for(const mid of mids)for(const variant of ['constant20','sine20_0p5Hz']){
   await evaluate(`(async()=>{$('case').value=${JSON.stringify(mid)};$('variant').value=${JSON.stringify(variant)};await loadCase();})()`);
   const r=await evaluate(`(()=>{state.yaw=.6;state.pitch=Math.PI/2;state.frame=state.case.frames-1;draw();const fit=layout(),p=state.case,v=state.variant;let direction=0;for(const [i,path] of [p.base_head_mount,v.head_mount].entries()){const a=geometry.project(path[0],state.yaw,state.pitch),b=geometry.project(path.at(-1),state.yaw,state.pitch),u=fit.paths[i][0],w=fit.paths[i].at(-1);direction=Math.max(direction,Math.abs(b[0]-a[0]-w[0]+u[0]),Math.abs(b[1]-a[1]-w[1]+u[1]));}const rms=Math.sqrt(v.acceleration.reduce((sum,a,i)=>sum+a.reduce((t,x,k)=>t+(x-p.base_acceleration[i][k])**2,0),0)/p.frames);return {direction,accelerationError:Math.abs(rms-v.metrics.head_acceleration_difference_vector_RMS_m_s2),zero:v.metrics.joint_positions_max_abs_m===0&&v.metrics.humanml263_max_abs===0,sourceZero:v.metrics.source_regeneration_acceleration_max_abs_m_s2===0&&v.metrics.paired_bridge_acceleration_max_abs_m_s2===0,angle:v.metrics.head_orientation_difference_max_deg,finite:!($('summary').textContent+$('metrics').textContent).match(/NaN|undefined/)};})()`);
   assert(r.zero&&r.sourceZero&&r.angle>19.9&&r.finite&&r.direction<1e-10&&r.accelerationError<1e-8);views++;maxDirection=Math.max(maxDirection,r.direction);maxAcceleration=Math.max(maxAcceleration,r.accelerationError);
  }
  await evaluate("$('camera').click();state.frame=0;$('play').click()");await pause(250);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('motion').scrollIntoView({block:'start'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'sensor-representation.png'),Buffer.from(png.data,'base64'));
  assert.equal(errors.length,0);const receipt={status:'passed',views,source_options:8,variants:2,all_joint_and_feature_differences_exact_zero:true,head_planar_direction_max_error:maxDirection,acceleration_RMS_replay_max_error:maxAcceleration,console_errors:errors,generated_IMU_closure_certified:false};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }catch(error){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(error),errors},null,2)+'\n');throw error;}finally{ws?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
