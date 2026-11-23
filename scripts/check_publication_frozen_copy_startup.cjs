// Startup-only check: permit the initial published checkpoint and check full-evaluation waiting state.
const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const output=path.resolve(process.argv[2]);fs.mkdirSync(output,{recursive:false});
const chrome='/home/a200/.cache/ms-playwright/chromium_headless_shell-1161/chrome-linux/headless_shell',base='http://127.0.0.1:8001',pause=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const child=spawn(chrome,['--no-sandbox','--disable-gpu','--remote-debugging-port=0',`--user-data-dir=${output}/chrome-profile`,'about:blank'],{stdio:['ignore','ignore','pipe']});let socket;const errors=[];const deadline=Date.now()+240000;
 try{
  const url=await new Promise((resolve,reject)=>{let stderr='';const timeout=setTimeout(()=>reject(Error('Chrome startup timeout')),15000);child.stderr.on('data',c=>{stderr+=c;const m=stderr.match(/DevTools listening on (ws:\/\/\S+)/);if(m){clearTimeout(timeout);resolve(m[1]);}});child.on('exit',code=>reject(Error('Chrome exited '+code+' '+stderr)));});
  socket=new WebSocket(url);await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject;});let sequence=0;const pending=new Map();
  socket.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const item=pending.get(d.id);if(!item)return;pending.delete(d.id);clearTimeout(item.timeout);d.error?item.reject(Error(JSON.stringify(d.error))):item.resolve(d.result);}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails);else if(d.method==='Runtime.consoleAPICalled'&&d.params.type==='error')errors.push(d.params.args.map(a=>a.value||a.description));};
  const send=(method,params={},sessionId)=>new Promise((resolve,reject)=>{const id=++sequence,timeout=setTimeout(()=>{pending.delete(id);reject(Error('CDP timeout '+method));},20000);pending.set(id,{resolve,reject,timeout});socket.send(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})}));});
  const t=await send('Target.createTarget',{url:'about:blank'}),attached=await send('Target.attachToTarget',{targetId:t.targetId,flatten:true}),session=attached.sessionId;
  await send('Page.enable',{},session);await send('Runtime.enable',{},session);await send('Emulation.setDeviceMetricsOverride',{width:1560,height:1120,deviceScaleFactor:1,mobile:false},session);
  const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},session);if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
  const waitFor=async expression=>{while(Date.now()<deadline){if(await evaluate(expression))return;await pause(60);}throw Error('Deadline '+expression);};
  await send('Page.navigate',{url:base+'/static/frozen-copy-review.html'+(process.argv.includes('--probe')?'?stage=probe':'')},session);await waitFor("document.body?.dataset.caseReady==='true'");await evaluate("$('follow').checked=false");
  const points=await evaluate('state.live.points.map(p=>({seed:p.seed,update:p.update}))');assert(points.length>=1);
  let pages=0,frames=0,panelFrames=0;
  for(const p of points){
   await evaluate(`(async()=>{$('seed').value=${p.seed};await refresh();$('update').value=${p.update};await loadPoint();})()`);
   for(const mid of ['001539','002137','014437','012696']){
    await evaluate(`(async()=>{$('case').value=${JSON.stringify(mid)};await loadCase();})()`);
    const r=await evaluate("(()=>{for(let f=0;f<state.case.frames;f++){state.frame=f;draw();}snapshots();return {frames:state.case.frames,panels:state.case.panels.length,mid:state.case.motion_id,finite:!($('per-case').textContent+$('checkpoint-table').textContent+$('validation-table').textContent).match(/NaN|undefined/)};})()");assert.equal(r.mid,mid);assert.equal(r.panels,p.update===0?2:process.argv.includes('--probe')?3:5);assert(r.finite);pages++;frames+=r.frames;panelFrames+=r.frames*r.panels;
    if(mid==='002137')assert((await evaluate("$('text-scope').textContent")).includes('截断'));
   }
  }
  const last=points.at(-1);await evaluate(`(async()=>{$('seed').value=${last.seed};await refresh();$('update').value=${last.update};await loadPoint();$('case').value='001539';await loadCase();})()`);
  await evaluate("state.frame=0;draw();$('play').click()");await pause(180);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('frame').value=state.case.frames-1;$('frame').dispatchEvent(new Event('input'));$('motion-0').scrollIntoView({block:'center'})");assert(await evaluate('state.frame===state.case.frames-1'));
  const before=await evaluate('state.yaw'),box=await evaluate("(()=>{const r=$('motion-0').getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+140};})()");await send('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...box},session);await send('Input.dispatchMouseEvent',{type:'mouseMoved',button:'left',buttons:1,x:box.x+30,y:box.y},session);await send('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,x:box.x+30,y:box.y},session);assert.notEqual(await evaluate('state.yaw'),before);
  await evaluate("$('top-view').click()");const error=await evaluate("(()=>{const f=layout();return Math.max(...state.case.panels.map((p,i)=>{const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=f.paths[i][0],v=f.paths[i].at(-1);return Math.max(Math.abs((b[0]-a[0])-(v[0]-u[0])),Math.abs((b[1]-a[1])-(v[1]-u[1])));}))})()");assert(error<1e-10);
  const bounds=await evaluate("(()=>{const f=layout(),y=state.case.panels.flatMap(p=>p.motion.flatMap(pose=>displayed(pose).map(v=>110+f.body.point(geometry.project(v,state.yaw,state.pitch))[1])));return {min:Math.min(...y),max:Math.max(...y)};})()");assert(bounds.min>=120&&bounds.max<=295);
  await evaluate("$('world-position').checked=false;$('world-position').dispatchEvent(new Event('change'))");assert(await evaluate('displayed(state.case.panels[0].motion[0])[0][0]===0'));
  for(const [name,expr] of [['training-overview','window.scrollTo(0,0)'],['001539-world',"$('camera').click();$('world-position').checked=true;draw();$('caption').scrollIntoView()"],['001539-top',"$('top-view').click();$('caption').scrollIntoView()"]]){await evaluate(expr);const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(output,name+'.png'),Buffer.from(png.data,'base64'));}
  await send('Page.navigate',{url:base+'/static/frozen-copy-full-review.html'},session);
  await waitFor("document.getElementById('status')?.textContent==='等待训练完成与核验'");
  assert((await evaluate("document.getElementById('pipeline-status').textContent")).includes('training'));
  const fullPNG=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);
  fs.writeFileSync(path.join(output,'full-evaluation-waiting.png'),Buffer.from(fullPNG.data,'base64'));
  const LAN=await fetch('http://10.21.22.119:8001/static/frozen-copy-review.html');assert.equal(LAN.status,200);assert.equal(errors.length,0);
  const result={status:'passed',published_points:points,source_pages:pages,all_frame_renders:frames,panel_frame_renders:panelFrames,playback:true,last_frame:true,synchronous_rotation:true,world_position_toggle:true,head_joint:15,top_view_direction_max_error:error,body_bounds:bounds,finite_numeric_tables:true,caption_truncation_visible:true,LAN_HTTP_status:LAN.status,console_errors:errors,full_evaluation_waiting_state:true,model_calls:0,semantic_reviews_added:0};fs.writeFileSync(path.join(output,'browser_check.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
 }catch(error){fs.writeFileSync(path.join(output,'failure.json'),JSON.stringify({status:'failed',error:String(error),console_errors:errors},null,2)+'\n');throw error;}finally{socket?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
