// Real browser checks. --completed requires actual completed results, never a mock.
const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process');
const out=path.resolve(process.argv[2]),complete=process.argv.includes('--completed'),probe=process.argv.includes('--probe');fs.mkdirSync(out,{recursive:false});
const pause=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const child=spawn('/home/a200/.cache/ms-playwright/chromium_headless_shell-1161/chrome-linux/headless_shell',['--no-sandbox','--disable-gpu','--remote-debugging-port=0',`--user-data-dir=${out}/profile`,'about:blank'],{stdio:['ignore','ignore','pipe']});let ws;const errors=[];const deadline=Date.now()+600000;
 try{
  const url=await new Promise((resolve,reject)=>{let s='';const timeout=setTimeout(()=>reject(Error('Chrome startup timeout')),15000);child.stderr.on('data',c=>{s+=c;const m=s.match(/DevTools listening on (ws:\/\/\S+)/);if(m){clearTimeout(timeout);resolve(m[1]);}});child.on('exit',code=>reject(Error('Chrome startup exit '+code)));});
  ws=new WebSocket(url);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});let id=0;const pending=new Map();
  ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);if(!p)return;pending.delete(d.id);clearTimeout(p.timeout);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result);}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails);else if(d.method==='Runtime.consoleAPICalled'&&d.params.type==='error')errors.push(d.params.args);};
  const send=(method,params={},sessionId)=>new Promise((resolve,reject)=>{const n=++id,timeout=setTimeout(()=>reject(Error('CDP timeout '+method)),30000);pending.set(n,{resolve,reject,timeout});ws.send(JSON.stringify({id:n,method,params,...(sessionId?{sessionId}:{})}));});
  const t=await send('Target.createTarget',{url:'about:blank'}),a=await send('Target.attachToTarget',{targetId:t.targetId,flatten:true}),session=a.sessionId;
  await send('Page.enable',{},session);await send('Runtime.enable',{},session);await send('Emulation.setDeviceMetricsOverride',{width:1520,height:1100,deviceScaleFactor:1,mobile:false},session);
  const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},session);if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
  await send('Page.navigate',{url:'http://127.0.0.1:8001/static/direct-review.html'+(probe?'?stage=probe':'')},session);
  while(!(await evaluate("document.body?.dataset.caseReady==='true'"))){if(Date.now()>deadline)throw Error('Page readiness timeout');await pause(60);}
  assert.equal(await evaluate("$('case').options.length"),157);assert.equal(await evaluate("$('seed').options.length"),probe?1:3);assert.equal(await evaluate("$('sampling').options.length"),3);
  assert.equal(await evaluate('state.live.total_samples'),probe?314:942);assert(await evaluate("$('motion-0').getBoundingClientRect().width<=400"));
  if(complete){assert.equal(await evaluate('state.live.status'),'completed');assert.equal(await evaluate('state.live.passes.length'),probe?23:27);assert((await evaluate("$('completion-text').textContent")).includes('已完成'));}
  const mids=await evaluate('state.live.examples.map(r=>r.motion_id)'),seeds=await evaluate('state.live.training_seeds'),sampling=await evaluate('state.live.sampling_seeds');
  const views=complete?mids.map(mid=>[seeds[0],sampling[0],mid]):mids.slice(0,4).map(mid=>[seeds[0],sampling[0],mid]);
  if(complete)for(const seed of seeds)for(const sample of sampling)for(const mid of ['001539','002137','014437','012696'])if(seed!==seeds[0]||sample!==sampling[0])views.push([seed,sample,mid]);
  let pages=0,frames=0,panelFrames=0;
  for(const [seed,sample,mid] of views){
   if(Date.now()>deadline)throw Error('Browser whole-check deadline');
   await evaluate(`(async()=>{$('seed').value=${seed};$('sampling').value=${sample};$('case').value=${JSON.stringify(mid)};await loadCase();})()`);
   const r=await evaluate("(()=>{state.frame=0;draw();state.frame=state.case.frames-1;draw();$('top-view').click();snapshots();const fit=layout();let error=0;for(const [i,p] of state.case.panels.entries()){const a=geometry.project(p.motion[0][15],state.yaw,state.pitch),b=geometry.project(p.motion.at(-1)[15],state.yaw,state.pitch),u=fit.paths[i][0],v=fit.paths[i].at(-1);error=Math.max(error,Math.abs(b[0]-a[0]-v[0]+u[0]),Math.abs(b[1]-a[1]-v[1]+u[1]));}return {mid:state.case.motion_id,frames:state.case.frames,panels:state.case.panels.length,error,finite:!($('summary-table').textContent+$('per-case').textContent).match(/NaN|undefined/)};})()");
   assert.equal(r.mid,mid);assert(r.frames>=40&&r.frames<=196);assert(r.finite);assert(r.error<1e-10);if(complete)assert.equal(r.panels,6);pages++;frames+=r.frames;panelFrames+=r.frames*r.panels;
  }
  await evaluate("(async()=>{$('seed').value=20261012;$('sampling').value=20261112;$('case').value='001539';await loadCase();state.frame=0;$('play').click();})()");await pause(180);assert(await evaluate('state.frame>0'));await evaluate("$('play').click();$('review-note').value='browser binding probe';$('review-note').dispatchEvent(new Event('input'))");assert((await evaluate('JSON.stringify(state.notes)')).includes('browser binding probe'));
  await evaluate("delete state.notes['20261012:20261112:001539'];localStorage.setItem(KEY,JSON.stringify(state.notes));$('review-note').value='';$('camera').click();$('motions').scrollIntoView({block:'center'})");
  const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},session);fs.writeFileSync(path.join(out,'full-comparison.png'),Buffer.from(png.data,'base64'));
  if(complete){await evaluate("(async()=>{$('scope').value='preview';refreshChoices();$('case').value='001539';await loadCase();})()");assert.equal(await evaluate('state.case.panels.length'),3);assert.equal(await evaluate("$('case').options.length"),4);}
  let previewPages=0;
  if(complete){const points=await evaluate('state.live.training_points.map(p=>({seed:p.seed,update:p.update}))');await evaluate("$('follow-checkpoint').checked=false;$('scope').value='preview'");for(const p of points){await evaluate(`$('seed').value=${p.seed};refreshChoices();$('checkpoint').value=${p.update}`);for(const mid of ['001539','002137','014437','012696']){await evaluate(`(async()=>{$('case').value=${JSON.stringify(mid)};await loadCase();})()`);assert.equal(await evaluate('state.case.panels.length'),3);assert(await evaluate("!$('per-case').textContent.match(/NaN|undefined/)"));previewPages++;}}}
  assert.equal(errors.length,0);const result={status:'passed',mode:complete?'completed':'running',pages,previewPages,frames,panelFrames,source_options:157,training_seeds:probe?1:3,generative_sampling_repeats:3,direct_predictions_per_source:1,head_world_top_direction_max_error_below:1e-10,finite_metric_tables:true,completion_card:complete?'actual completed results':'incremental publication with reused comparators',model_forwards:0,console_errors:errors};fs.writeFileSync(path.join(out,'browser_check.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
 }catch(e){fs.writeFileSync(path.join(out,'failure.json'),JSON.stringify({status:'failed',error:String(e),errors},null,2)+'\n');throw e;}finally{ws?.close();child.kill();}
})().catch(e=>{console.error(e);process.exitCode=1;});
