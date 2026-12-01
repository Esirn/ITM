'use strict';
const gridBase='/analysis-assets/forearm-half-grid-20261201-v1/';
const selectedView=new URLSearchParams(location.search).get('view');
const titles={test:'512 个测试来源',mm:'固定同一文本与双前臂示范',straight:'直腿站立',squat:'下蹲',conflict:'下蹲，同时要求双臂静止'};
const tab=Object.hasOwn(titles,selectedView)?selectedView:'test';
const editing=['straight','squat','conflict'].includes(tab);
const gridView=editing?'edit/'+tab:tab;
const mmPanel=tab==='mm';
const contrasts={full:'100%',half:'50%',full_feedback:'100%＋末端修正',half_feedback:'50%＋末端修正'};
const multiLabels={fulla:'100% · 噪声 A',halfa:'50% · 噪声 A',fullb:'100% · 噪声 B',halfb:'50% · 噪声 B'};
const el=id=>document.getElementById(id);
el('title').textContent=titles[tab];
el('design').textContent=editing?'32 个开发来源保留同一前臂示范，更换文本。汇总覆盖三份权重与三次采样。':mmPanel?'32 个测试来源，每份权重对每个固定条件生成十次。回放展示两次噪声下、末端修正前的动作。':'固定文本引导 2.5、采样噪声和双前臂观测。开发集选出的 50% 与原 100% 各比较修正前后；每个完成的 512 来源组合进入阶段汇总。';
el('seed').textContent=mmPanel?'回放固定训练种子 20261012；A、B 分别采用采样种子 20261112、20261115。':'回放固定训练种子 20261012、采样种子 20261112，橙色与青色分别标出左、右前臂。';
function gridTable(headers,values) {
    const t=document.createElement('table'),head=t.createTHead().insertRow(),body=t.createTBody();
    for(const title of headers){const th=document.createElement('th');th.textContent=title;head.append(th);}
    for(const valuesRow of values){const row=body.insertRow();for(const v of valuesRow)row.insertCell().textContent=typeof v==='number'?v.toFixed(3):v;}
    return t;
}
async function fetchGrid(path) {
    const response=await fetch(gridBase+path,{cache:'no-store'});
    if(!response.ok)throw Error('读取失败 '+path+' ('+response.status+')');
    return response.json();
}
async function refreshGrid() {
    const state=await fetchGrid('dashboard.json');
    el('status').textContent=state.cards.map((c,i)=>{
        const remaining=c.status==='running'?' · 全队列预计剩余 '+Math.ceil(c.eta_seconds/60)+' 分钟':'';
        return 'GPU '+i+' · '+c.done+'/'+c.total+' · '+(c.error || (c.status==='completed'?'完成':c.stage) || c.status)+remaining;
    }).join('　');
    const path=state.summaries[gridView];
    if(path){
        const r=await fetchGrid(path);
        if(mmPanel){
            el('coverage').textContent='32 来源 × 3 份权重 × 10 次采样';
            el('summary').replaceChildren(gridTable(['方法','45 对嵌入距离','协议 9 对距离','左右差 RMSE (m/s²)'],
                Object.entries(contrasts).map(([key,label])=>[label,r.means[key].mm45,r.means[key].mm9,r.means[key].relative_accel_rmse])));
        }else{
            el('coverage').textContent=r.n+' 来源 × '+r.weight_draw_cells+' 组权重与噪声'+(path.endsWith('summary.json')?' · 完整':' · 阶段读数');
            for(const key of Object.keys(contrasts)) for(const f of ['contact_coverage','contact_speed_m_s']) r.means[key][f]=r.geometry[f].means?.[key];
            el('summary').replaceChildren(table(r.means));
            el('denominator').textContent='各条件均有近地帧的来源数为 '+r.geometry.contact_speed_m_s.n+'。';
            if(r.generation)el('generation').replaceChildren(gridTable(['方法','FID','Matching','R@1'],
                Object.entries(contrasts).map(([key,label])=>[label,r.generation[key].FID,r.generation[key].Matching,r.generation[key].R1])));
            if(editing && state.complete){
                const edits=await fetchGrid('edit/summary.json'),c=edits.contrasts;
                el('generation').replaceChildren(gridTable(['方法','下蹲减直腿膝屈角 (°)','加入双臂静止要求后的腕速变化 (m/s)'],
                    Object.entries(contrasts).map(([key,label])=>[label,c.squat_minus_straight_knee_deg[key].mean,c.conflict_minus_squat_wrist_m_s[key].mean])));
            }
        }
    }
    return state.complete;
}
window.forearmSchedule={root:gridBase+gridView+'/',plan:gridBase+'plan.json',idsKey:editing?'edit_ids':'review_ids',
    methods:mmPanel?multiLabels:contrasts,knee:editing,refresh:refreshGrid};
if(['head-absolute','head-controlnet'].includes(selectedView)){
    const arch=selectedView.slice(5),base='/analysis-assets/head-half-grid-20261201-v1/';
    const methods={full:'100% 引导',half:'50% 引导'};
    let count=0,reviewIds=[];
    el('title').textContent='头部 IMU · '+(arch==='absolute'?'逐层适配器':'ControlNet 式控制支路');
    el('design').textContent='双前臂队列完成后自动启动。固定单头输入和文本引导 2.5，同一模型比较 100% 与 50%，均关闭末端修正。每种结构共 512 个来源 × 3 份权重 × 3 次采样。';
    el('seed').textContent='橙色标出头部。回放采用训练种子 20261012、采样种子 20261112。';
    document.querySelectorAll('footer a').forEach((a,i)=>{a.href=base+(i<2?'gpu'+i+'.log':arch+'/progress.json');});
    async function headRefresh(){
        async function get(path){
            const r=await fetch(base+path,{cache:'no-store'});
            if(!r.ok)throw Error('读取失败 '+path);
            return r.json();
        }
        if(!reviewIds.length)reviewIds=(await get('plan.json')).review_ids;
        const s=await get(arch+'/progress.json');
        count=s.done||0;
        const state={waiting:'等待双前臂队列完成',waiting_gpu:'等待 GPU 可用',running:'运行中',completed:'完成',stopped:'已停止'};
        el('status').textContent=state[s.status]+' · '+count+'/4608'+(s.status==='running'?' · 预计剩余 '+Math.ceil(s.eta_seconds/60)+' 分钟':'')+(s.error?' · '+s.error:'');
        // The progress counter is written before population reduction finishes.
        if(count>=32){
            const f=count>=4608 && s.status==='completed'?'summary':count>512?'latest':'first32';
            const r=await fetch(base+arch+'/'+f+'.json',{cache:'no-store'});
            if(r.ok){
                const d=await r.json();el('coverage').textContent=d.n+' 来源 × '+d.cells+' 组权重与噪声';
                el('summary').replaceChildren(table(d.means));
                if(d.generation)el('generation').replaceChildren(gridTable(['方法','FID','Matching','R@1'],
                    Object.entries(methods).map(([key,label])=>[label,d.generation[key].FID,d.generation[key].Matching,d.generation[key].R1])));
            }
        }
        return s.status==='completed'||s.status==='stopped';
    }
    window.forearmSchedule={root:base+arch+'/',plan:base+'plan.json',head:true,methods,refresh:headRefresh,
        reviewReady:mid=>reviewIds.includes(mid)&&reviewIds.indexOf(mid)<count,
        metricColumns:{head_acceleration_RMSE_m_s2:'头部安装点 RMSE (m/s²)',matching:'Matching',jerk_absolute_m_s3:'全身 jerk (m/s³)',height_contact_coverage:'近地覆盖率',floor_penetration_mean_proxy_m:'穿透代理 (m)'}};
}
if(['window-raw','window-feedback','window-straight','window-squat','window-conflict'].includes(selectedView)){
    const view=selectedView.slice(7),isEdit=['straight','squat','conflict'].includes(view);
    const base=isEdit?'/analysis-assets/forearm-window-edits-20261201-v1/':'/analysis-assets/forearm-guidance-window-20261201-v1/';
    const methods={full:'全程 100%',half:'全程 50%',early:'仅去噪前半程',late:'仅去噪后半程'};
    el('title').textContent='IMU 引导时段 · '+(isEdit?titles[view]:(view==='raw'?'末端修正前':'末端修正后'));
    el('design').textContent='157 个开发来源。去噪从 999 步开始，到 0 步结束。前半程和后半程各启用 500 步全强度 IMU；全程 50% 的引导系数总和相同。四组共享逐步噪声和文本强度。';
    if(isEdit)el('design').textContent='时段主对照完成后自动运行。32 个开发来源固定双前臂示范、权重和噪声，比较更换文本后的膝屈角和腕速。';
    document.querySelectorAll('footer a').forEach((a,i)=>{a.href=base+(i<2?'gpu'+i+'.log':'plan.json');});
    document.querySelector('footer a:last-child').textContent='冻结计划';
    const read=async path=>{const r=await fetch(base+path,{cache:'no-store'});if(!r.ok)throw Error(path+' HTTP '+r.status);return r.json();};
    let reviews=[],counts=[0,0];
    async function refreshWindow(){
        if(!reviews.length)reviews=(await read('plan.json')).review_ids;
        const cards=await Promise.all([0,1].map(i=>read((isEdit?'':view+'/')+i+'/progress.json')));
        counts=cards.map(c=>c.done||0);
        el('status').textContent=cards.map((c,i)=>'GPU '+i+' · '+c.done+'/'+c.total+' · '+(c.error || (c.status==='waiting'?'等待时段主对照':c.status==='completed'?'完成':'预计剩余 '+Math.ceil(c.eta_seconds/60)+' 分钟'))).join('　');
        const complete=cards.every(c=>c.status==='completed');
        const first=cards.every(c=>c.done>=(isEdit?96:32));
        if(first){
            const file=complete?'summary':isEdit || (cards[0].done>158 && cards[1].done>156)?'latest':'first32';
            const response=await fetch(base+view+'/'+file+'.json',{cache:'no-store'});
            if(response.ok){
                const r=await response.json();el('coverage').textContent=r.n+' 个来源 × '+r.weight_draw_cells+' 组权重与噪声';
                for(const key of Object.keys(methods))for(const f of ['contact_coverage','contact_speed_m_s'])r.means[key][f]=r.geometry[f].means?.[key];
                el('summary').replaceChildren(table(r.means));
                el('denominator').textContent='共同近地脚速分母为 '+r.geometry.contact_speed_m_s.n+' 个来源。';
                if(r.generation)el('generation').replaceChildren(gridTable(['方法','FID','Matching','R@1'],Object.entries(methods).map(([k,label])=>[label,r.generation[k].FID,r.generation[k].Matching,r.generation[k].R1])));
            }
        }
        return complete;
    }
    for(const a of document.querySelectorAll('nav a[href*="window-"]')){
        a.addEventListener('click',()=>{const mid=el('source').value;if(mid){const u=new URL(a.href);u.searchParams.set('mid',mid);a.href=u.href;}});
    }
    window.forearmSchedule={root:base+view+'/',plan:base+'plan.json',methods,knee:isEdit,refresh:refreshWindow,reviewReady:mid=>{const n=reviews.indexOf(mid);return n>=0 && counts[n%2]>=(1+Math.floor(n/2))*(isEdit?6:2);}};
}
