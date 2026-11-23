// Real Chromium/CDP checks for the full data manifest and285 review-priority clips.
const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const output=path.resolve(process.argv[2]);fs.mkdirSync(output,{recursive:false});
const chrome='/home/a200/.cache/ms-playwright/chromium_headless_shell-1161/chrome-linux/headless_shell',base='http://127.0.0.1:8001',pause=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const child=spawn(chrome,['--no-sandbox','--disable-gpu','--remote-debugging-port=0',`--user-data-dir=${output}/chrome-profile`,'about:blank'],{stdio:['ignore','ignore','pipe']});let socket;const errors=[];const deadline=Date.now()+180000;
 try{
  const url=await new Promise((resolve,reject)=>{let stderr='';const timeout=setTimeout(()=>reject(Error('Chrome startup timeout')),15000);child.stderr.on('data',c=>{stderr+=c;const m=stderr.match(/DevTools listening on (ws:\/\/\S+)/);if(m){clearTimeout(timeout);resolve(m[1]);}});child.on('exit',code=>reject(Error('Chrome exited '+code+' '+stderr)));});
  socket=new WebSocket(url);await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject;});let sequence=0;const pending=new Map();
  socket.onmessage=e=>{const data=JSON.parse(e.data);if(data.id){const item=pending.get(data.id);if(!item)return;pending.delete(data.id);clearTimeout(item.timeout);data.error?item.reject(Error(JSON.stringify(data.error))):item.resolve(data.result);}else if(data.method==='Runtime.exceptionThrown')errors.push(data.params.exceptionDetails);};
  const send=(method,params={},sessionId)=>new Promise((resolve,reject)=>{const id=++sequence,timeout=setTimeout(()=>{pending.delete(id);reject(Error('CDP timeout '+method));},20000);pending.set(id,{resolve,reject,timeout});socket.send(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})}));});
  const target=await send('Target.createTarget',{url:'about:blank'}),attached=await send('Target.attachToTarget',{targetId:target.targetId,flatten:true}),session=attached.sessionId;
  await send('Page.enable',{},session);await send('Runtime.enable',{},session);await send('Emulation.setDeviceMetricsOverride',{width:1540,height:1120,deviceScaleFactor:1,mobile:false},session);
  const evaluate=async expression=>{const result=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},session);if(result.exceptionDetails)throw Error(JSON.stringify(result.exceptionDetails));return result.result.value;};
  const waitFor=async expression=>{while(Date.now()<deadline){if(await evaluate(expression))return;await pause(60);}throw Error('Deadline '+expression);};
  await send('Page.navigate',{url:base+'/static/data-review.html'},session);await waitFor("document.body?.dataset.ready==='true'");
  assert.equal(await evaluate('state.manifest.cases.length'),1437);assert.equal(await evaluate('state.manifest.subdatasets'),14);
  assert.equal(await evaluate("document.querySelectorAll('#case option').length"),285);
  assert(!(await evaluate("$('checks').textContent+$('metrics').textContent+$('normalization').textContent")).match(/NaN|undefined/));
  const priority=await evaluate('state.manifest.cases.filter(r=>r.review_priority).map(r=>r.motion_id)');assert.equal(priority.length,285);
  let pages=0,poses=0;
  for(const mid of (process.env.ITM_DATA_QUICK?priority.slice(0,1):priority)){
   await evaluate(`(async()=>{$('case').value=${JSON.stringify(mid)};await loadCase();})()`);
   const result=await evaluate("(()=>{for(let i=0;i<8;i++){state.frame=Math.round(i*(state.case.frames-1)/7);draw();}drawSnapshots();return {mid:state.case.motion_id,frames:state.case.frames,finite:!($('per-case').textContent.match(/NaN|undefined/))};})()");assert.equal(result.mid,mid);assert(result.finite);pages++;poses+=8;
  }
  await evaluate("$('split').value='val';filterCases()");console.log(await evaluate("({split:$('split').value,priority:$('priority').value,subdataset:$('subdataset').value,search:$('search').value,options:$('case').options.length})"));await waitFor("state.case.split==='val'");assert.equal(await evaluate("$('case').options.length"),157);
  await evaluate("$('split').value='train';filterCases()");await waitFor("state.case.split==='train'");assert.equal(await evaluate("$('case').options.length"),128);
  await evaluate("$('priority').value='all';$('split').value='all';filterCases()");assert.equal(await evaluate("$('case').options.length"),1437);
  await evaluate("$('search').value='001539';filterCases()");await waitFor("state.case.motion_id==='001539'");assert.equal(await evaluate("$('case').options.length"),1);
  await evaluate("state.frame=0;draw();$('play').click()");await pause(180);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('frame').value=state.case.frames-1;$('frame').dispatchEvent(new Event('input'))");assert(await evaluate('state.frame===state.case.frames-1'));
  await evaluate("$('motion').scrollIntoView({block:'center'})");const before=await evaluate('state.yaw'),box=await evaluate("(()=>{const r=$('motion').getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+80};})()");await send('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...box},session);await send('Input.dispatchMouseEvent',{type:'mouseMoved',button:'left',buttons:1,x:box.x+30,y:box.y},session);await send('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,x:box.x+30,y:box.y},session);assert.notEqual(await evaluate('state.yaw'),before);
  await evaluate("$('top-view').click()");const directionError=await evaluate("(()=>{const a=state.case.motion[0][15],b=state.case.motion.at(-1)[15],p=geometry.project(a,state.yaw,state.pitch),q=geometry.project(b,state.yaw,state.pitch),u=geometry.planar(a,state.yaw),v=geometry.planar(b,state.yaw);return Math.max(Math.abs((q[0]-p[0])-(v[0]-u[0])),Math.abs((q[1]-p[1])-(v[1]-u[1])));})()");assert(directionError<1e-10);
  await evaluate("$('world-position').checked=false;$('world-position').dispatchEvent(new Event('change'))");assert(await evaluate("displayed(state.case.motion[0])[0][0]===0&&displayed(state.case.motion[0])[0][2]===0"));
  await evaluate("$('behavior').value='uncertain';$('order').value='uncertain';$('hold').value='uncertain';$('review-note').value='automated UI persistence check, not a semantic review';saveNote()");assert(await evaluate("JSON.parse(localStorage.getItem(KEY))['001539'].behavior==='uncertain'"));await evaluate("delete state.notes['001539'];localStorage.setItem(KEY,JSON.stringify(state.notes));reviewCount();$('camera').click();$('world-position').checked=true;draw();drawSnapshots()");
  for(const [name,expression] of [
   ['data-overview',"window.scrollTo(0,0)"],
   ['001539-GT-world',"$('caption').scrollIntoView()"],
   ['001539-GT-top',"$('top-view').click();$('caption').scrollIntoView()"]]){
   await evaluate(expression);const screenshot=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(output,name+'.png'),Buffer.from(screenshot.data,'base64'));
  }
  const LAN=await fetch('http://10.21.22.119:8001/static/data-review.html');assert.equal(LAN.status,200);assert.equal(errors.length,0);
  const result={status:'passed',browser:'Real Chromium via CDP',manifest_sources:1437,review_priority_pages:pages,validation_pages:157,stratified_training_pages:128,uniform_pose_renders:poses,snapshot_pose_renders:pages*8,playback:true,last_frame:true,rotation:true,world_position_toggle:true,head_joint:15,top_view_direction_max_error:directionError,split_and_search_filters:true,finite_numeric_tables:true,review_persistence_test:true,semantic_reviews_added:0,LAN_HTTP_status:LAN.status,console_errors:errors,model_calls:0};fs.writeFileSync(path.join(output,'browser_check.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
 }catch(error){fs.writeFileSync(path.join(output,'failure.json'),JSON.stringify({status:'failed',error:String(error),console_errors:errors},null,2)+'\n');throw error;}finally{socket?.close();child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
