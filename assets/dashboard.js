(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const fmt = (value, digits = 1) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : '—';
  function el(tag, attrs = {}, text = '') {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== '') node.textContent = text;
    return node;
  }
  function line(target, series, options = {}) {
    if (!target) return;
    target.innerHTML = '';
    const width = 900, height = options.height || 290;
    const pad = {l:58,r:18,t:14,b:34};
    const iw = width-pad.l-pad.r, ih=height-pad.t-pad.b;
    const all = series.flatMap(item => item.data.filter(value => value !== null && Number.isFinite(value)));
    if (!all.length) { target.innerHTML='<div class="empty">No plotted data for this selection.</div>'; return; }
    let min = options.yMin ?? Math.min(...all), max = options.yMax ?? Math.max(...all);
    if (min === max) { min -= 1; max += 1; }
    const xVals = options.x || series[0].data.map((_,i)=>i);
    const count = Math.max(1,xVals.length);
    const xAt = i => pad.l+(count===1?iw/2:i/(count-1)*iw);
    const yAt = v => pad.t+(max-v)/(max-min)*ih;
    const svg=el('svg',{viewBox:`0 0 ${width} ${height}`,class:'chart',role:'img','aria-label':options.ariaLabel||'Interactive line chart'});
    const ticks=options.ticks||5;
    for(let t=0;t<=ticks;t++){
      const value=max-(max-min)*t/ticks, y=pad.t+ih*t/ticks;
      svg.append(el('line',{x1:pad.l,y1:y,x2:width-pad.r,y2:y,class:'gridline'}));
      svg.append(el('text',{x:pad.l-8,y:y+3,'text-anchor':'end',class:'axis-label'},options.yFormat?options.yFormat(value):fmt(value,options.digits??0)));
    }
    svg.append(el('line',{x1:pad.l,y1:pad.t+ih,x2:width-pad.r,y2:pad.t+ih,class:'axisline'}));
    const labelN=Math.min(5,count);
    for(let i=0;i<labelN;i++){
      const idx=labelN===1?0:Math.round(i*(count-1)/(labelN-1));
      svg.append(el('text',{x:xAt(idx),y:height-9,'text-anchor':'middle',class:'axis-label'},options.xFormat?options.xFormat(xVals[idx],idx):String(xVals[idx])));
    }
    series.forEach((item,seriesIndex)=>{
      let path='', active=false;
      item.data.forEach((value,index)=>{
        if(value===null||!Number.isFinite(value)){active=false;return;}
        const command=active?'L':'M';
        path+=`${command}${xAt(index).toFixed(2)},${yAt(Math.max(min,Math.min(max,value))).toFixed(2)} `;
        active=true;
      });
      svg.append(el('path',{d:path.trim(),class:'series-line',stroke:item.color||'var(--blue)','stroke-dasharray':item.dash?'5 5':'none',opacity:item.opacity??1}));
      if(item.points){
        item.data.forEach((value,index)=>{
          if(value===null||!Number.isFinite(value))return;
          svg.append(el('circle',{cx:xAt(index),cy:yAt(Math.max(min,Math.min(max,value))),r:index===options.selectedIndex?5:2.4,fill:item.color||'var(--blue)',class:'chart-dot',opacity:index===options.selectedIndex?1:.7}));
        });
      }
      if(options.selectedIndex!==undefined && options.selectedIndex>=0 && options.selectedIndex<count && series[0].data[options.selectedIndex]!==null){
        if(seriesIndex===0)svg.append(el('line',{x1:xAt(options.selectedIndex),y1:pad.t,x2:xAt(options.selectedIndex),y2:pad.t+ih,class:'chart-marker'}));
      }
    });
    target.append(svg);
    if(options.interactive){
      let tip=target.querySelector('.chart-tooltip');
      if(!tip){tip=document.createElement('div');tip.className='chart-tooltip';target.append(tip);}
      svg.addEventListener('pointermove',event=>{
        const rect=svg.getBoundingClientRect();
        const ratio=Math.max(0,Math.min(1,(event.clientX-rect.left-rect.width*pad.l/width)/(rect.width*iw/width)));
        const index=Math.round(ratio*(count-1));
        const title=options.xFormat?options.xFormat(xVals[index],index):String(xVals[index]);
        tip.textContent=title+'\n'+series.map(item=>`${item.name}: ${item.data[index]===null?'—':(options.tooltipFormat?options.tooltipFormat(item.data[index],item,index):fmt(item.data[index],options.tooltipDigits??2))}`).join('\n');
        const box=target.getBoundingClientRect();tip.style.display='block';tip.style.left=`${Math.max(4,Math.min(event.clientX-box.left+12,box.width-175))}px`;tip.style.top=`${Math.max(4,event.clientY-box.top-48)}px`;
      });
      svg.addEventListener('pointerleave',()=>{tip.style.display='none';});
      svg.addEventListener('click',event=>{
        const rect=svg.getBoundingClientRect();
        const ratio=Math.max(0,Math.min(1,(event.clientX-rect.left-rect.width*pad.l/width)/(rect.width*iw/width)));
        target.dispatchEvent(new CustomEvent('vizpoint',{detail:{index:Math.round(ratio*(count-1))}}));
      });
    }
  }
  function bars(target,items,options={}){
    if(!target)return; target.innerHTML='';
    if(!items.length){target.innerHTML='<div class="empty">No scenarios match these controls.</div>';return;}
    const width=900,height=options.height||280,pad={l:48,r:15,t:18,b:58};
    const iw=width-pad.l-pad.r,ih=height-pad.t-pad.b;
    const values=items.map(d=>Number(d.value));
    const lo=options.min??Math.min(0,...values),hi=options.max??Math.max(...values);
    const y=v=>pad.t+ih-(v-lo)/(hi-lo||1)*ih;
    const svg=el('svg',{viewBox:`0 0 ${width} ${height}`,class:'chart',role:'img','aria-label':options.ariaLabel||'Interactive bar chart'});
    for(let t=0;t<=4;t++){
      const val=lo+(hi-lo)*t/4,yy=y(val);
      svg.append(el('line',{x1:pad.l,y1:yy,x2:width-pad.r,y2:yy,class:'gridline'}));
      svg.append(el('text',{x:pad.l-7,y:yy+3,'text-anchor':'end',class:'axis-label'},options.yFormat?options.yFormat(val):fmt(val,1)));
    }
    const step=iw/items.length,bw=Math.min(54,step*.63);
    items.forEach((item,i)=>{
      const xx=pad.l+i*step+(step-bw)/2,yy=y(item.value),base=y(lo);
      const rect=el('rect',{x:xx,y:Math.min(yy,base),width:bw,height:Math.max(1,Math.abs(base-yy)),rx:5,fill:item.color||options.color||'var(--blue)',opacity:i===0?1:.66});
      const title=el('title',{},`${item.label}: ${options.yFormat?options.yFormat(item.value):fmt(item.value,2)}${item.detail?`\n${item.detail}`:''}`);rect.append(title);svg.append(rect);
      svg.append(el('text',{x:xx+bw/2,y:height-40,'text-anchor':'middle',class:'axis-label'},item.short||item.label));
      svg.append(el('text',{x:xx+bw/2,y:Math.min(yy,base)-5,'text-anchor':'middle',class:'axis-label'},options.barLabel?options.barLabel(item.value):fmt(item.value,1)));
    });
    target.append(svg);
  }
  function legend(target,items){
    if(!target)return;target.innerHTML='';
    items.forEach(item=>{const node=document.createElement('span');node.className='legend-item';node.innerHTML=`<i class="legend-swatch" style="background:${esc(item.color)}"></i>${esc(item.name)}`;target.append(node);});
  }
  window.DashCharts={line,bars,legend,fmt};
})();
