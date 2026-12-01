'use strict';
function drawArmCurves(data, labels) {
    const section=document.getElementById('timeSeries');
    section.hidden=!data;
    if(!data)return;
    const palette=['#264477','#a74318','#087459','#7b4c9b','#815e14'];
    const series=Object.entries(labels).map(([key,label],n)=>{
        const heights=data.motions[key].map(frame=>{
            const up=frame[12].map((v,i)=>v-frame[0][i]);
            const length=Math.hypot(...up);
            return [20,21].map(wrist=>up.reduce((sum,v,i)=>sum+v*(frame[wrist][i]-frame[9][i]),0)/length);
        });
        return {label,color:palette[n],heights};
    });
    document.getElementById('legend').replaceChildren(...series.map(({label,color})=>{
        const text=document.createElement('span');
        text.style.color=color;text.style.marginRight='1.3rem';text.textContent='━ '+label;
        return text;
    }));
    const all=series.flatMap(s=>s.heights.flat());
    const lo=Math.floor(Math.min(...all)*4)/4;
    const hi=Math.max(lo+.25,Math.ceil(Math.max(...all)*4)/4);
    const duration=(series[0].heights.length-1)/20;
    const figures=['左腕','右腕'].map((hand,index)=>{
        const figure=document.createElement('figure'),caption=document.createElement('figcaption'),canvas=document.createElement('canvas');
        caption.textContent=hand+'高度（米）';canvas.width=510;canvas.height=175;canvas.style.background='white';
        canvas.setAttribute('aria-label',hand+'在各条件下随时间变化的高度');
        const c=canvas.getContext('2d'),x=t=>45+448*t/duration,y=h=>144-128*(h-lo)/(hi-lo);
        c.font='12px sans-serif';c.fillStyle='#394750';
        for(let tick=lo;tick<=hi+.001;tick+=.25){
            c.beginPath();c.strokeStyle='#dbe0df';c.moveTo(x(0),y(tick));c.lineTo(x(duration),y(tick));c.stroke();
            c.fillText(tick.toFixed(2),2,y(tick)+4);
        }
        c.fillText('0 s',x(0),166);c.fillText(duration.toFixed(2)+' s',x(duration)-28,166);
        for(const s of series){
            c.beginPath();c.lineWidth=2;c.strokeStyle=s.color;
            s.heights.forEach((height,j)=>{if(j===0)c.moveTo(x(0),y(height[index]));else c.lineTo(x(j/20),y(height[index]));});
            c.stroke();
        }
        figure.append(caption,canvas);return figure;
    });
    document.getElementById('curves').replaceChildren(...figures);
}
