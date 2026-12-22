'use strict';
(() => {
const $ = id => document.getElementById(id);
const data = JSON.parse($('payload').textContent);
const esc = s => String(s ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = Number.isFinite;
const fmt = (v,d=2) => num(v) ? v.toFixed(d) : '—';
const pretty = n => !num(n) ? '—' : String(+n.toPrecision(6));
const signed = n => !num(n) ? '—' : (n>0?'+':'')+fmt(n);
// Use the exponent *after* rounding the uncertainty (e.g. 0.0999 → 0.10).
// Numeric payloads, fits and plot coordinates retain their original precision.
function measurement(value,error){
  if(!num(value)||!num(error)||error<=0)return [pretty(value),error===0?'0':'—'];
  const [digits,exponent]=error.toExponential(1).split('e');
  const places=1-Number(exponent);
  if(places>12||places< -10)return [pretty(value),digits+'e'+exponent];
  const factor=10**Math.max(0,-places);
  const format=n=>{
    const v=places<0?Math.round(Math.abs(n)/factor)*factor:Math.abs(n);
    const text=v.toFixed(Math.max(0,places));
    return n<0&&Number(text)!==0?'-'+text:text;
  };
  return [format(value),format(Number(digits+'e'+exponent))];
}
function plusMinus(value,error,showSign=false){
  const [v,e]=measurement(value,error);
  return (showSign&&Number(v)>0?'+':'')+v+(e==='—'?'':' ± '+e);
}
const seq = n => Array.from({length:n},(_,i)=>i);
const mean = a => a.reduce((s,v)=>s+v,0)/a.length;
const color = i => 'var(--c'+i%10+')';
// Canvas needs resolved RGB values, not CSS light-dark() expressions.
const probe=document.createElement('span');
probe.hidden=true;
document.body.append(probe);
const colors=new Map();
function css(name){
  if(!colors.has(name)){
    probe.style.color='var('+name+')';
    colors.set(name,getComputedStyle(probe).color);
  }
  return colors.get(name);
}
const tint = c => c.startsWith('var(')?css(c.slice(4,-1)):c;
const swatch = (c,text,shape='') => `<span><i class="dot ${shape}" style="--tint:${c}"></i>${esc(text)}</span>`;
const table = (headers,rows,cls='') => `<div class="scroll"><table class="${cls}"><thead><tr>${headers.map(x=>'<th>'+esc(x)+'</th>').join('')}</tr></thead><tbody>${rows.map(row=>'<tr>'+row.map(cell=>'<td>'+cell+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`;
const empty = msg => `<div class="empty">${esc(msg)}</div>`;
const section = (name,body) => `<section><div class="bar"><h2>${esc(name)}</h2></div>${body}</section>`;
const select = (id,label,items,value) => `<label class="lbl">${esc(label)}<select id="${id}">${items.map(([v,name])=>`<option value="${esc(v)}" ${String(v)===String(value)?'selected':''}>${esc(name)}</option>`).join('')}</select></label>`;
const check = (kind,v,label,on,c='var(--accent)') => `<label class="check" style="--tint:${c}"><input type="checkbox" data-check="${kind}" value="${esc(v)}" ${on?'checked':''}>${esc(label)}</label>`;
const buttons = (action,items,current) => `<div class="group">${items.map(([v,label])=>`<button data-action="${action}" value="${esc(v)}" aria-pressed="${v===current}">${esc(label)}</button>`).join('')}</div>`;
const modelName = m => m.k+'K';
const tag = m => swatch(color(m.k),modelName(m));
const z = m => m.stats.evidence?.[0];
const period = (m,i=1) => m?.rv?.components[i-1]?.period ?? m?.parameters.find(p=>p.name==='Period '+i)?.value_median;
const rms = a => Math.sqrt(mean(a.map(x=>x*x)));
const unpacked = new WeakMap();
function unpack(pair) {
  if (!unpacked.has(pair)) {
    const bytes=Uint8Array.from(atob(pair[1]),c=>c.charCodeAt(0));
    const dv=new DataView(bytes.buffer);
    unpacked.set(pair,Float64Array.from({length:bytes.length/4},(_,i)=>dv.getFloat32(i*4,true)+pair[0]));
  }
  return unpacked.get(pair);
}
const selections = new Map();
let run, focus, visible, baseline, tab='overview', state, charts=[], hover=null;
const shown = () => run.models.filter(m=>visible.has(m.k));
const selected = () => run.models.find(m=>m.k===focus);
const reference = () => run.models.find(m=>m.k===baseline);
function comparable(a,b) {
  return a.mode===b.mode && a.rv?.shared===b.rv?.shared && a.epoch===b.epoch &&
    a.astro?.signature===b.astro?.signature;
}
function leader(r) {
  if (r.models.some(m=>!num(z(m))||!comparable(r.models[0],m))) return null;
  return r.models.reduce((a,b)=>z(a)>=z(b)?a:b);
}
function pair(m){
  const i=run.models.indexOf(m);
  return [m.k,(run.models[i-1]??run.models[i+1]??m).k];
}
function resetLocal(){
  state={parameterSummary:state?.parameterSummary??data.parameterSummary,
    posteriorView:state?.posteriorView,figureBlock:state?.figureBlock,
    sampleSection:'ladder',temperature:'T',stepScale:'linear',smooth:50,hiddenTemp:new Set(),param:0,
    view:'phase',hidden:new Set(),removed:new Set(),planet:1,astro:0,display:'native',
    amType:'r',compareAL:false,orbitSamples:false,landmarks:true,skyErrors:true,errors:true,raw:focus===0,band:true,epoch:0,
    group:'All',spectrum:'rv',window:false,aliases:false,range:'full',coord:'physical',prior:true};
  hover=null;
}
function pickRun(i,initial,reset=false){
  if(run)selections.set(run,{visible,focus,baseline});
  run=data.runs[i];
  if(!reset && selections.has(run)){
    ({visible,focus,baseline}=selections.get(run));
    resetLocal();
    return;
  }
  const primary=run.models.find(m=>m.k===initial)??leader(run)??run.models.at(-1);
  const keys=pair(primary);
  visible=new Set(keys);
  // Keep 1K minus 0K in the same direction across repeated runs.
  focus=initial??Math.max(...keys);
  baseline=keys.find(k=>k!==focus)??focus;
  resetLocal();
}
function reconcile(){
  const list=shown();
  if(!visible.has(focus)){focus=list.at(-1).k;resetLocal();}
  if(!visible.has(baseline)||baseline===focus)baseline=(list.find(m=>m.k!==focus)??list[0]).k;
}
function render(){
  const active=document.activeElement;
  const comparisons=Array.from(document.querySelectorAll('details[data-reference][open]'),el=>el.dataset.reference);
  const checkKey=active?.dataset.check,checkValue=active?.value;
  reconcile();
  const m=selected(),list=shown(),best=leader(run);
  const names=run.models.map(a=>[a.k,modelName(a)]);
  const picked=names.filter(([k])=>visible.has(k));
  const opts=data.runs.map((r,i)=>[i,r.name.replace('run_','Run ')]);
  $('runs').innerHTML=opts.length>5?select('chooseRun','Run',opts,data.runs.indexOf(run)):buttons('run',opts,data.runs.indexOf(run));
  const meta=[m.mode||(m.astro?'Astrometry':'RV'),m.rv?m.rv.t.length+' RV measurements':null,m.rv?fmt(m.rv.t.reduce((a,b)=>Math.max(a,b))-m.rv.t.reduce((a,b)=>Math.min(a,b)),0)+' days':null,
    m.mass?'M★ '+pretty(m.mass)+' M☉':null,num(m.feh)?'[Fe/H] '+fmt(m.feh):null];
  $('subtitle').textContent=meta.filter(Boolean).join('   ·   ');
  $('models').innerHTML=`<div class="line" role="group" aria-label="Visible models"><strong>Show</strong>
    ${names.map(([k,label])=>check('model',k,label,visible.has(k),color(k))).join('')}
    <button class="quiet" data-action="all">All</button><button class="quiet" data-action="pair">Default pair</button></div>
    <div class="line">${select('focus','Focus',picked,m.k)}${list.length>1?select('baseline','Compare to',picked.filter(([k])=>k!==focus),baseline):''}</div>`;
  const last=$('models').querySelector('input:checked');
  if(last && list.length===1)last.disabled=true;
  const pages=[['overview','Overview'],['rv','Radial velocities'],['astro','Astrometry'],['period','Periodograms'],['posterior','Posterior']];
  if(m.sampling)pages.push(['sampling','Sampling']);
  if(data.runs.some(r=>r.models.some(a=>a.canvas?.length)))pages.push(['canvas','Canvas']);
  $('tabs').innerHTML=pages.map(([key,title])=>`<button data-action="tab" value="${key}" aria-pressed="${key===tab}">${title}</button>`).join('');
  $('notice').innerHTML=`<div class="bar note"><span>${best?'Highest ln Z in run: '+modelName(best)+(visible.has(best.k)?'':' (hidden)'):'Evidence ranking unavailable · incomplete evidence or different data'}</span><span>${list.length} of ${run.models.length} models shown</span></div>`;
  charts=[];hover=null;
  $('panel').innerHTML=({overview,rv:radial,astro:astrometry,period:periodograms,posterior,sampling,canvas:gallery})[tab]();
  for(const el of $('panel').querySelectorAll('[data-figure]')){
    const image=m.canvas[Number(el.dataset.figure)];
    if(el.tagName==='IMG')el.src=image.src;
    else el.href=image.src;
  }
  for(const el of document.querySelectorAll('details[data-reference]'))el.open=comparisons.includes(el.dataset.reference);
  for(const p of charts)mountChart(p);
  if(tab==='astro')moveEpoch();
  if(checkKey)Array.from(document.querySelectorAll('input[data-check]')).find(
    el=>el.dataset.check===checkKey&&el.value===checkValue)?.focus({preventScroll:true});
}
function canvasImages(figures){
  return figures.map(f=>`<figure class="reference"><figcaption>${esc(f.name)}</figcaption>
    <img loading="lazy" data-figure="${selected().canvas.indexOf(f)}" alt="Canvas · ${esc(f.name)}"></figure>`).join('');
}
// Render just one high-resolution block at a time, reusing the same embedded
// file on the Posterior and Canvas tabs, even for snapshots without draws.
function posteriorFigures(m,explorer){
  const images=m.canvas??[];
  const views=[['corner','Corner'],['scatter','Scatter']].filter(([g])=>images.some(f=>f.group===g));
  if(!views.length)return explorer?posteriorExplorer(m):'';
  if(explorer&&m.posterior?.columns)views.unshift(['explore','Explorer']);
  const group=views.find(([v])=>v===state.posteriorView)?.[0]??views[0][0];
  const tabs=buttons('posteriorView',views,group);
  if(group==='explore')return tabs+posteriorExplorer(m);
  const files=images.filter(f=>f.group===group);
  const current=files.find(f=>f.name===state.figureBlock)??files[0];
  const label=views.find(([key])=>key===group)[1];
  const index=images.indexOf(current);
  const ext=current.src.slice(11,current.src.indexOf(';'));
  const filename=[data.target,run.name,modelName(m),group,current.name].join('-')+'.'+ext;
  return `<section class="posterior-figure"><div class="bar">${tabs}
    ${select('figureBlock','Block',files.map(f=>[f.name,f.name]),current.name)}</div>
    <div class="bar"><h2>${modelName(m)} · ${label} · Cold chain</h2>
    <div class="line">${check('actualSize',0,'Actual size',state.actualSize)}
    <a data-figure="${index}" download="${esc(filename)}">${esc(ext.toUpperCase())} ↓</a></div></div>
    <div class="scroll${state.actualSize?' actual':''}"><img data-figure="${index}"
    alt="${esc(label+' · '+current.name+' · '+modelName(m))}"></div></section>`;
}
function compareCanvas(...names){
  const matches=selected().canvas?.filter(f=>['models','betas'].includes(f.group)&&names.includes(f.name));
  const key=names[0].replace(/(?:_planet)?_\d+$/,'');
  return matches?.length?`<details data-reference="${esc(key)}"><summary>Compare with Canvas · ${modelName(selected())}</summary>${canvasImages(matches)}</details>`:'';
}
function gallery(){
  const m=selected(),images=m.canvas??[];
  if(!images.length)return empty('No Canvas figures saved for '+modelName(m)+'.');
  return posteriorFigures(m,false)+['models','betas'].map(group=>{
    const files=images.filter(f=>f.group===group);
    return files.length?section(modelName(m)+(group==='models'?' · Model fits':' · Temperature ladder'),canvasImages(files)):'';
  }).join('');
}
function chart(yLabel,xLabel,series,options={}){
  const id='plot'+charts.length;
  const keys=[...new Map(series.filter(s=>s.name).map(s=>[s.name,s])).values()];
  const label=yLabel+(options.residuals?' and residuals':'')+' vs '+xLabel;
  const symbol=s=>s.cross?'cross':s.diamond?'diamond':s.type==='dots'?'':s.type==='bar'?'bar-key':s.dashed?'dashed':'line-key';
  charts.push({id,xLabel,yLabel,series,options,keys});
  return `<div class="figure"><div class="fhead">
    <div class="legend">${keys.map(s=>swatch(s.c,s.name,symbol(s))).join('')}</div>
    <button data-action="download" value="${id}" aria-label="Export ${esc(label)} as PNG">PNG ↓</button></div>
    <canvas role="img" aria-label="${esc(label)}" id="${id}"></canvas></div>`;
}

function extent(series,key){
  let lo=Infinity,hi=-Infinity;
  for(const s of series){
    const a=s[key];
    for(let i=0;i<a.length;i++)if(num(a[i])){
      const err=key==='y'?(s.err?.[i]??0):0;
      lo=Math.min(lo,a[i]-err,key==='y'?(s.low?.[i]??Infinity):Infinity);
      hi=Math.max(hi,a[i]+err,key==='y'?(s.high?.[i]??-Infinity):-Infinity);
    }
  }
  if(!num(lo))return [0,1];
  const pad=hi>lo?(hi-lo)*.055:Math.max(Math.abs(lo)*.06,1);
  return [lo-pad,hi+pad];
}

// Positions are always in data coordinates, including log10(period) on a GLS plot.
function ticks(lo,hi,count,log=false,reverse=false){
  const step=(hi-lo)/count,base=10**Math.floor(Math.log10(step));
  const decade=log && hi-lo>=1.5;
  const delta=decade?Math.ceil(step):base*([1,2,2.5,5,10].find(f=>f*base>=step*.84)??10);
  const major=[],minor=[];
  for(let i=0,start=Math.floor(lo/delta);i<2*count+3;i++){
    const v=(start+i)*delta;
    if(v>hi)break;
    if(v>=lo){
      const n=log?10**v:reverse?-v:v;
      const text=(log?pretty(n):String(+n.toPrecision(12))).replaceAll('-','−');
      major.push({v,text});
    }
    for(let j=1;j<(decade?9:5);j++){
      const pos=v+(decade?Math.log10(j+1):delta*j/5);
      if(pos>lo&&pos<hi&&(!decade||delta===1))minor.push(pos);
    }
  }
  return {major,minor};
}

const mono=getComputedStyle(document.documentElement).getPropertyValue('--plot-font');
function layoutAxes(ctx,p,w,h,top,printing,sharedLeft){
  const o=p.options,compact=w<490;
  const fs=printing?20:compact?14:16,labelSize=printing?22:compact?17:19;
  const frame=printing?3:compact?1.6:2;
  const T=top+fs,B=p.hideX?h:h-labelSize-fs-22;
  let [x0,x1]=o.x??extent(p.series,'x'),[y0,y1]=o.y??extent(p.series,'y');
  if(o.positive)y0=0;
  if(o.phase){x0=-.019;x1=1.019;}
  ctx.font=fs+'px '+mono;
  const width=text=>ctx.measureText(text).width;
  const maxWidth=t=>Math.max(0,...t.major.map(item=>width(item.text)));
  const ny=Math.max(2,Math.min(6,Math.floor((B-T)/(fs*1.9))));
  const margin=Math.ceil(labelSize+24+maxWidth(ticks(y0,y1,ny,o.logY)));
  if(sharedLeft==='measure')return margin;
  const L=sharedLeft??margin;
  const R=w-(compact?12:24);
  if(o.square){
    const ratio=Math.max((x1-x0)/(R-L),(y1-y0)/(B-T)),cx=(x0+x1)/2,cy=(y0+y1)/2;
    x0=cx-ratio*(R-L)/2;x1=2*cx-x0;y0=cy-ratio*(B-T)/2;y1=2*cy-y0;
  }
  const X=v=>L+(R-L)*(v-x0)/(x1-x0),Y=v=>B-(B-T)*(v-y0)/(y1-y0);
  const yt=ticks(y0,y1,ny,o.logY);
  let nx=Math.max(2,Math.min(8,Math.floor((R-L)/65)));
  let xt=ticks(x0,x1,nx,o.log,o.reverse);
  while(nx>2 && maxWidth(xt)+14>(R-L)/nx)xt=ticks(x0,x1,--nx,o.log,o.reverse);
  const ink=printing?'#151515':css('--ink');
  ctx.fillStyle=ctx.strokeStyle=ink;
  ctx.textBaseline='middle';
  ctx.textAlign='right';
  for(const {v,text} of yt.major)ctx.fillText(text,L-10,Y(v),L-labelSize-18);
  ctx.textAlign='center';
  let end=0;
  for(const {v,text} of p.hideX?[]:xt.major){
    const half=width(text)/2;
    const x=Math.min(X(v),w-half-2);
    if(x-half>end){ctx.fillText(text,x,B+fs*.9);end=x+half+6;}
  }
  ctx.font=labelSize+'px '+mono;
  if(!p.hideX)ctx.fillText(p.xLabel,(L+R)/2,h-labelSize*.65,R-L+12);
  ctx.save();ctx.translate(labelSize*.75,(T+B)/2);ctx.rotate(-Math.PI/2);
  ctx.fillText(p.yLabel,0,0,B-T+14);
  ctx.restore();
  function line(a,b,c,d){ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.stroke();}
  if(y0<0&&y1>0&&!o.square&&o.zero){
    ctx.strokeStyle=printing?'#888':css('--note');ctx.lineWidth=1;
    line(L,Y(0),R,Y(0));
  }
  function spines(){
    ctx.strokeStyle=ink;ctx.lineWidth=frame;ctx.strokeRect(L,T,R-L,B-T);
    for(const major of [false,true]){
      const len=(major?8:4)*(compact ? .75 : 1);
      ctx.lineWidth=frame*(major ? .8 : .48);
      for(const v of major?xt.major.map(t=>t.v):xt.minor){
        line(X(v),B,X(v),B-len);line(X(v),T,X(v),T+len);
      }
      for(const v of major?yt.major.map(t=>t.v):yt.minor){
        line(L,Y(v),L+len,Y(v));line(R,Y(v),R-len,Y(v));
      }
    }
  }
  return {L,R,T,B,X,Y,line,spines,x0,x1};
}

function marker(ctx,x,y,r,diamond,cross=false){
  ctx.beginPath();
  if(cross){
    ctx.fillRect(x-r,y-1.3,2*r,2.6);ctx.fillRect(x-1.3,y-r,2.6,2*r);return;
  }else if(diamond){
    ctx.moveTo(x,y-r);ctx.lineTo(x+r,y);ctx.lineTo(x,y+r);ctx.lineTo(x-r,y);ctx.closePath();
  }else ctx.arc(x,y,r,0,2*Math.PI);
  ctx.fill();
}
function exportLegend(ctx,keys,w,paint){
  ctx.font='17px '+mono;ctx.textBaseline='middle';
  let x=30,y=23;
  for(const s of keys){
    const width=ctx.measureText(s.name).width+58;
    if(x>30 && x+width>w){x=30;y+=30;}
    ctx.fillStyle=ctx.strokeStyle=paint(s.c);
    if(s.type==='dots'){
      marker(ctx,x+12,y,6,s.diamond,s.cross);
    }else{
      ctx.lineWidth=s.type==='bar'?10:2.5;
      ctx.setLineDash(s.dashed?[5,4]:[]);
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+24,y);ctx.stroke();ctx.setLineDash([]);
    }
    ctx.fillStyle='#151515';ctx.fillText(s.name,x+32,y,w-80);
    x+=width;
  }
  return keys.length?y+10:0;
}

function draw(p){renderFigure(p,$(p.id),false);}
function renderFigure(p,canvas,printing){
  const o=p.options;
  const w=printing?960:canvas.clientWidth;
  if(!w)return;
  const scale=printing?3:Math.min(3,Math.max(2,window.devicePixelRatio||1));
  const h=printing?(o.square?920:o.residuals?760:600):(o.height??260)+84;
  const paper=printing?'#fff':css('--paper');
  const paint=c=>{
    if(!printing)return tint(c);
    if(c==='var(--ink)')return '#151515';
    if(c==='var(--note)')return '#555';
    return tint(c.replace('var(--c','var(--print'));
  };
  if(!printing)canvas.style.height=h+'px';
  canvas.width=w*scale;canvas.height=h*scale;
  const ctx=canvas.getContext('2d');
  ctx.scale(scale,scale);ctx.fillStyle=paper;ctx.fillRect(0,0,w,h);
  const top=printing?exportLegend(ctx,p.keys,w,paint):0;
  p.hits=[];
  const panels=[[p,h,top]];
  if(o.residuals){
    const split=top+(h-top-60)*.67;
    const options={...o,x:extent([...p.series,...o.residuals],'x')};
    panels[0]=[{...p,options,hideX:true},split,top];
    panels.push([{...p,options,series:o.residuals,yLabel:'O − C (m/s)'},h,split]);
  }
  const axes=(panel,end,start,left)=>layoutAxes(ctx,panel,w,end,start,printing,left);
  const left=o.residuals?Math.max(...panels.map(args=>axes(...args,'measure'))):undefined;
  for(const args of panels){
    drawPanel(ctx,args[0],axes(...args,left),printing,paint,paper);
  }
}
function drawPanel(ctx,p,axes,printing,paint,paper){
  const o=p.options,S=p.series;
  const {L,R,T,B,X,Y,line,spines,x0,x1}=axes;
  p.xAt=v=>x0+(v-L)*(x1-x0)/(R-L);
  ctx.save();ctx.beginPath();ctx.rect(L,T,R-L,B-T);ctx.clip();
  for(const s of S){
    const c=paint(s.c);ctx.fillStyle=c;ctx.strokeStyle=c;ctx.lineWidth=(s.width??1.8)*(printing?1.25:1);
    // Plasma's cold end is dark indigo. Preserve the exact colour, but
    // separate it from the dark canvas with a thin, screen-only rim.
    const rim=s.temperature&&!printing&&s.c.startsWith('#')&&parseInt(s.c.slice(1,3),16)<160;
    ctx.globalAlpha=printing && s.info ? 1 : (s.alpha??1);
    if(s.low){
      ctx.beginPath();s.x.forEach((v,i)=>ctx.lineTo(X(v),Y(s.low[i])));
      for(let i=s.x.length-1;i>=0;i--)ctx.lineTo(X(s.x[i]),Y(s.high[i]));
      ctx.closePath();ctx.globalAlpha=.17;ctx.fill();ctx.globalAlpha=1;
    }
    if(s.dashed)ctx.setLineDash([4,4]);
    if(s.type==='segments'){
      for(let i=0;i<s.x.length;i+=2){
        ctx.strokeStyle=s.colors[i/2];
        line(X(s.x[i]),Y(s.y[i]),X(s.x[i+1]),Y(s.y[i+1]));
      }
    }else if(s.type==='bar'){
      s.x.forEach((x,i)=>ctx.fillRect(X(x-s.step/2),Y(s.y[i]),Math.max(1,(R-L)*s.step/(x1-x0)-1),Y(0)-Y(s.y[i])));
    }else if(s.type==='dots'){
      s.x.forEach((v,i)=>{
        const a=X(v),b=Y(s.y[i]),d=(s.size??3.6)*(printing?1.22:1);
        if(!num(a)||!num(b))return;
        if(s.colors)ctx.fillStyle=ctx.strokeStyle=s.colors[i];
        if(s.err){ctx.lineWidth=printing?1.4:1;line(a,Y(s.y[i]-s.err[i]),a,Y(s.y[i]+s.err[i]));}
        if(rim){
          ctx.fillStyle=css('--temperature-rim');
          marker(ctx,a,b,d+1,s.diamond);
          ctx.fillStyle=c;
        }
        marker(ctx,a,b,d,s.diamond,s.cross);
        if(!printing&&s.info)p.hits.push({a,b,key:s.ids?.[i],text:()=>s.info(i)});
      });
    }else{
      ctx.beginPath();
      let drawing=false;
      s.x.forEach((v,i)=>{
        if(!num(v)||!num(s.y[i])){drawing=false;return;}
        if(drawing)ctx.lineTo(X(v),Y(s.y[i]));
        else ctx.moveTo(X(v),Y(s.y[i]));
        drawing=true;
      });
      if(rim){
        ctx.save();ctx.strokeStyle=css('--temperature-rim');ctx.lineWidth+=1.4;ctx.stroke();ctx.restore();
      }
      ctx.stroke();if(s.fill){ctx.globalAlpha=.12;ctx.fill();}
    }
    ctx.setLineDash([]);ctx.globalAlpha=1;
  }
  const markerSize=printing?16:13;
  ctx.font=markerSize+'px '+mono;
  ctx.textAlign='center';
  const labelRows=[-Infinity,-Infinity,-Infinity];
  for(const mark of [...(o.markers||[])].sort((a,b)=>a.x-b.x)){
    if(mark.x<x0||mark.x>x1)continue;
    ctx.strokeStyle=ctx.fillStyle=paint(mark.c);ctx.setLineDash([3,4]);line(X(mark.x),T,X(mark.x),B);ctx.setLineDash([]);
    const half=ctx.measureText(mark.label).width/2+5;
    const px=Math.max(L+half+5,Math.min(R-half-5,X(mark.x)));
    const row=labelRows.findIndex(end=>px-half>end);
    if(row>=0){
      const py=T+markerSize+6+row*(markerSize+5);
      ctx.fillStyle=paper;ctx.fillRect(px-half,py-markerSize/2-2,2*half,markerSize+4);
      ctx.fillStyle=paint(mark.c);ctx.fillText(mark.label,px,py);labelRows[row]=px+half;
    }
  }
  if(!printing&&p.cursor){
    ctx.fillStyle=css('--ink');ctx.strokeStyle=css('--paper');ctx.lineWidth=2;
    ctx.beginPath();ctx.arc(X(p.cursor[0]),Y(p.cursor[1]),5,0,Math.PI*2);ctx.fill();ctx.stroke();
  }
  if(!printing&&hover!=null)for(const hit of p.hits)if(hit.key===hover){
    ctx.strokeStyle=css('--ink');ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(hit.a,hit.b,6,0,Math.PI*2);ctx.stroke();
  }
  ctx.restore();
  spines();
}
function mountChart(p){
  draw(p);
  const canvas=$(p.id);
  if(p.options.click){canvas.style.cursor='pointer';canvas.onclick=e=>p.options.click(p.xAt(e.offsetX));}
  canvas.onpointermove=e=>{
    if(!p.hits.length||!$('readout'))return;
    let best=null,d=196;
    for(const pt of p.hits){
      const dist=(pt.a-e.offsetX)**2+(pt.b-e.offsetY)**2;
      if(dist<d){best=pt;d=dist;}
    }
    $('readout').textContent=best?best.text():'';
    if(hover!==(best?.key??null)){hover=best?.key??null;charts.forEach(draw);}
  };
  canvas.onpointerleave=()=>{if(hover!=null){hover=null;charts.forEach(draw);}};
}
// Redraw on paper without capturing the UI, hover rings or phone viewport.
function download(id){
  const a=document.createElement('a'),image=document.createElement('canvas');
  const plot=charts.find(p=>p.id===id);
  renderFigure({...plot},image,true);
  a.download=data.target+'-'+run.name+'-'+tab+'-'+id+'.png';
  image.toBlob(blob=>{
    a.href=URL.createObjectURL(blob);a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),10000);
  },'image/png');
}
const readout='<div class="readout" id="readout" role="status"></div>';
const phaseLabel=P=>'Orbital phase (P = '+pretty(P)+' d)';
const phase=(t,P)=>((t/P)%1+1)%1;
const validPeriod=()=>[selected(),...shown().slice().reverse()].map(m=>period(m)).find(v=>v>0);
function points(m,indices,x,y,c,extra={}){
  const r=m.rv;
  return {name:modelName(m),type:'dots',x:indices.map(x),y:indices.map(y),ids:indices.map(i=>r.flag[i]+':'+r.t[i]),c,alpha:.85,
    info:j=>{const i=indices[j];return modelName(m)+' · '+r.instruments[r.flag[i]]+' · '+(num(m.epoch)?'BJD '+fmt(m.epoch+r.t[i],5):'Day '+fmt(r.t[i],5))+' · '+plusMinus(y(i),extra.err?.[j]??r.err[i])+' m/s · Residual '+fmt(r.r[i])+' m/s';},...extra};
}

function moveSchedule(moves){
  if(!Array.isArray(moves)||!moves.length)return '—';
  const names={stretch:'Stretch',de:'DE',snooker:'DESnooker'};
  const total=moves.reduce((sum,m)=>sum+(m.weight??1),0);
  return moves.map(m=>esc(names[m.name]??m.name)+' '+pretty(100*(m.weight??1)/total)+'%').join(' · ');
}
const summaries=[['mean','Mean ± SD'],['median','Median · 16–84%'],['max','MAP · 68.27% HDI']];
function parameterEstimate(p){
  if(!p)return '—';
  if(num(p.fixed)||p.fixed===true)return pretty(num(p.fixed)?p.fixed:p.value)+' (fixed)';
  const mode=state.parameterSummary;
  const value=mode==='mean'?p.value_mean:mode==='max'?p.value_max:p.value_median;
  if(!num(value))return num(p.value)?'<span class="note">Fit: '+pretty(p.value)+'</span>':'—';
  if(mode==='mean')return plusMinus(value,p.sigma);
  const [lo,hi]=(mode==='max'?p.hdi68:p.q16_q84)??[];
  if(!num(lo)||!num(hi)||hi<lo)return pretty(value)+' <span class="note">[—]</span>';
  const outside=value<lo||value>hi;
  const title=esc((mode==='max'?'MAP':'Median')+' '+pretty(value)+' · ['+pretty(lo)+', '+pretty(hi)+']');
  // Offsets to the endpoints, not unsigned errors: a joint MAP can
  // lie outside the marginal HDI, putting both bounds on the same side.
  const upper=hi-value,lower=lo-value;
  const scale=Math.min(Math.abs(lower)||Infinity,Math.abs(upper)||Infinity);
  const offset=d=>d===0?'0':(d>0?'+':'−')+measurement(value,Math.abs(d))[1];
  return '<span title="'+title+'">'+measurement(value,scale)[0]+
    '<span class="asym"><span>'+offset(upper)+'</span><span>'+offset(lower)+'</span></span>'+
    (outside?'<sup class="outside" aria-label="outside interval">†</sup>':'')+'</span>';
}
function parameterNote(ms){
  const mode=state.parameterSummary;
  const text={mean:'Marginal mean ± posterior standard deviation.',
    median:'Marginal median with asymmetric errors to the 16th and 84th percentiles.',
    max:'MAP with signed offsets to the upper and lower bounds of the shortest marginal 68.27% HDI. Hover for the bounds.'}[mode];
  const sources=ms.filter(m=>m.interval_draws).map(m=>modelName(m)+': '+m.interval_draws.toLocaleString());
  const estimated=mode!=='mean'&&sources.length?' Intervals estimated from retained draws ('+sources.join(' · ')+').':'';
  const note=mode==='mean'?'':' † Estimate outside the interval. [—] Interval unavailable.';
  return '<p class="note">'+text+estimated+note+' Display only; fitted curves and residuals are unchanged. Prior bounds are not credible intervals. Planet numbers are as fitted, not matched between models.</p>';
}
function overview(){
  const ms=shown(),m=selected(),ref=reference(),rows=ms.map(a=>{
    const s=a.stats;
    return [tag(a),plusMinus(z(a),s.evidence?.[1]),fmt(s.like_max),fmt(s.BIC),fmt(s.AIC),fmt(s.chi2_red),fmt(s.RMSE),esc(a.estimator??'—')];
  });
  let html=table(['Model','ln Z ± error','ln L (saved)','BIC','AIC','χ²ν','RMS (m/s)','Estimator'],rows);
  if(m!==ref){
    const dz=num(z(m))&&num(z(ref))?z(m)-z(ref):NaN;
    const db=num(ref.stats.BIC)&&num(m.stats.BIC)?ref.stats.BIC-m.stats.BIC:NaN;
    const err=[m.stats.evidence?.[1],ref.stats.evidence?.[1]];
    html+=comparable(m,ref)?`<div class="score">${modelName(m)} vs ${modelName(ref)} &nbsp; · &nbsp; Δln Z &nbsp;${plusMinus(dz,err.every(num)?Math.hypot(...err):null,true)} &nbsp; · &nbsp; ΔBIC &nbsp;${signed(db)} &nbsp; <span class="note">Positive favours ${modelName(m)}</span></div>`:
      '<div class="warning">Observation sets or reference epochs differ. No direct evidence comparison.</div>';
  }
  const winners=new Set(data.runs.map(leader).filter(Boolean).map(a=>a.k));
  const warning=winners.size>1;
  const diag=data.runs.flatMap(r=>r.models.filter(a=>visible.has(a.k)).map(a=>[esc(r.name),tag(a),fmt(z(a)),esc(a.estimator??'—'),esc(a.setup?.join(' × ')??'—'),moveSchedule(a.moves),pretty(a.beta?.at(-1)),esc(a.storage),esc(a.version??'—'),esc(a.seed??'—'),esc(a.burnin??'—'),esc(a.thin??'—')]));
  html+=`<details class="${warning?'warning':''}"><summary>${warning?'Highest-evidence model changes across runs · Inspect sampling':'Sampling and evidence provenance'}</summary>
  ${table(['Run','Model','ln Z','Estimator','Sampler setup','Moves','Last β','Storage','Version','Seed','Discard','Thin'],diag)}
  <p>reddemcee: temperatures × walkers × sweeps × steps. Run settings and priors may differ. Δln Z errors assume independent estimates.</p></details>`;
  const snapshots=ms.filter(a=>a.retention);
  if(snapshots.length)html+='<details><summary>Posterior snapshots</summary>'+
    table(['Model','Saved draws','Production draws','Size (MB)','Suggested (MB)','Largest median shift'],snapshots.map(a=>{
      const r=a.retention;
      return [tag(a),r.saved_draws.toLocaleString(),r.available_draws.toLocaleString(),fmt(r.size_bytes/1e6),r.suggested_mb,
        num(r.max_median_shift_sigma)?esc(r.worst_parameter)+' · '+fmt(r.max_median_shift_sigma,4)+' σ':'—'];
    }))+'<p class="note">Fit statistics use the original run. Shifts compare saved and original marginal medians in posterior standard deviations. Draw counts are not effective sample sizes.</p></details>';
  const warnings=Array.from(new Set(ms.flatMap(a=>a.notes)));
  const flagged=ms.filter(a=>a.sampling?.warnings?.length);
  if(flagged.length)html+='<div class="warning">Sampling checks need review: '+flagged.map(a=>
    '<button data-action="samplingView" value="'+a.k+':ladder">'+modelName(a)+' · '+a.sampling.warnings.length+' flags</button>').join(' ')+'</div>';
  if(warnings.length)html+='<div class="warning">'+warnings.map(esc).join('<br>')+'</div>';
  const P=validPeriod(),phaseView=P&&state.view==='phase',rv=ms.filter(a=>a.rv);
  if(rv.length){
    const series=rv.map((a,j)=>points(a,seq(a.rv.t.length),i=>phaseView?phase(a.rv.t[i],P):a.rv.t[i],i=>a.rv.r[i],color(a.k),{diamond:j%2===1}));
    html+=`<section><div class="bar"><h2>Residuals by model</h2>${buttons('view',P?[['phase','Phase'],['time','Time'],['period','Periodogram']]:[['time','Time'],['period','Periodogram']],phaseView?'phase':'time')}</div>
      ${chart('Residuals (m/s)',phaseView?phaseLabel(P):'Elapsed time (d)',series,{phase:phaseView,zero:true})}${readout}</section>`;
  }
  const keys=Array.from(new Set(ms.flatMap(a=>Object.keys(a.stats.likelihood_components||{}))));
  const missions=Array.from(new Set(ms.flatMap(a=>a.astro?.missions.filter(d=>d.t).map(d=>d.name)??[])));
  if(missions.length)html+=section('Along-scan residual RMS · mas',table(['Mission',...ms.map(modelName)],missions.map(name=>[esc(name),...ms.map(a=>{
    const d=a.astro?.missions.find(item=>item.name===name);
    return d?fmt(rms(d.r),4):'—';
  })])));
  if(keys.length)html+=section('Log likelihood by dataset',table(['Dataset',...ms.map(modelName)],keys.map(name=>[esc(name),...ms.map(a=>fmt(a.stats.likelihood_components?.[name]))])));
  const names=Array.from(new Set(ms.flatMap(a=>a.parameters.map(p=>p.name))));
  const paramTable=items=>table(['Parameter','Prior bounds',...ms.map(modelName)],items.map(key=>{
    const params=ms.map(a=>a.parameters.find(p=>p.name===key));
    const bounds=params.map(p=>p&&priorBounds(p));
    const common=new Set(bounds.filter(Boolean)).size===1;
    const limits=common?bounds.find(Boolean):bounds.map((v,i)=>v?modelName(ms[i])+': '+v:'').filter(Boolean).join('<br>');
    const instrument=/^(Offset|Jitter) (\d+)$/.exec(key)?.[2];
    const labels=new Set(ms.map(a=>a.rv?.instruments[instrument]).filter(Boolean));
    const label=parameterLabel(key,params.find(Boolean)?.unit);
    return [esc(label)+(labels.size===1?' · '+esc([...labels][0]):''),limits,...params.map(p=>
      parameterEstimate(p))];
  }));
  const orbital=names.filter(n=>/^(Period|Amplitude|Eccentricity|Inclination|Jitter|Minimum Mass|Mass|Semi-Major Axis)/.test(n));
  if(names.length)html+='<section id="estimates"><div class="bar"><h2>'+(orbital.length?'Orbits and jitter':'Parameter estimates')+
    '</h2>'+buttons('parameterSummary',summaries,state.parameterSummary)+'</div>'+
    (orbital.length?paramTable(orbital):'')+parameterNote(ms)+
    '<details data-reference="parameters"><summary>All parameters</summary>'+paramTable(names)+'</details></section>';
  return html;
}
function radial(){
  const m=selected(),r=m.rv;
  if(!r)return empty('No RV observations or residuals saved for this model.');
  const instruments=Object.entries(r.instruments),planets=r.components;
  const phaseOptions=seq(m.k).filter(i=>period(m,i+1)>0).map(i=>[i+1,'Planet '+(i+1)]);
  const P=period(m,state.planet),focusComponent=planets[state.planet-1];
  const canCorrect=planets.length===m.k;
  const raw=state.raw||!canCorrect;
  const controls=instruments.map(([flag,name],j)=>check('instrument',flag,name,!state.hidden.has(flag),color(j))).join('')+
    check('errors',0,'Error bars',state.errors)+(canCorrect&&r.observed?check('raw',0,'Keep offsets & non-orbital terms',raw):'');
  const orbitControls=planets.map((o,i)=>check('component',i,'Planet '+(i+1),!state.removed.has(i))).join('');
  const top=[],bottom=[],fold=[],foldResiduals=[];
  const active=planets.filter((_,i)=>!state.removed.has(i));
  const velocity=i=>raw?r.observed[i]-planets.reduce((s,p,k)=>s+(state.removed.has(k)?p.fitted[i]:0),0)
    :r.r[i]+active.reduce((s,p)=>s+p.fitted[i],0);
  const folded=i=>phase(r.t[i],P);
  if(!raw&&active.length){
    const lines=active.map(p=>unpack(p.continuum)),[lo,hi]=r.bounds;
    const idx=seq(lines[0].length);
    top.push({name:'Keplerian fit',x:idx.map(i=>lo+i*(hi-lo)/(idx.length-1)),
      y:idx.map(i=>lines.reduce((s,line)=>s+line[i],0)),c:'var(--ink)'});
  }
  for(const [j,[flag,name]] of instruments.entries()){
    if(state.hidden.has(flag))continue;
    const ids=seq(r.t.length).filter(i=>String(r.flag[i])===flag);
    const options={name,err:state.errors?ids.map(i=>(r.sigma??r.err)[i]):null};
    if(r.observed){
      top.push(points(m,ids,i=>r.t[i],velocity,color(j),options));
      if(raw)top.push({name:'Fit at epochs',type:'dots',x:ids.map(i=>r.t[i]),y:ids.map(i=>velocity(i)-r.r[i]),c:'var(--ink)',size:2.7,diamond:true});
    }
    bottom.push(points(m,ids,i=>r.t[i],i=>r.r[i],color(j),options));
    if(P){
      foldResiduals.push(points(m,ids,folded,i=>r.r[i],color(j),options));
      if(focusComponent)fold.push(points(m,ids,folded,i=>r.r[i]+focusComponent.fitted[i],color(j),options));
    }
  }
  if(focusComponent){
    const o=focusComponent,band=state.band?o.band:null;
    fold.unshift({name:'Keplerian fit',x:seq(o.line.length).map(i=>i/(o.line.length-1)),y:o.line,c:'var(--ink)',low:band?.[0],high:band?.[1]});
  }
  let body=`<div class="tools">${controls}</div>`;
  if(r.observed)body+=`<div class="tools">${orbitControls}</div>`+
    chart('RV (m/s)','Elapsed time (d)',top,{zero:true,residuals:bottom,height:432})+
    '<p class="note">'+(raw?'Non-orbital terms retained.':'Offsets and non-orbital terms removed.')+
    ' O − C always uses the full fit.'+(state.errors&&r.sigma?' Error bars include fitted noise.':'')+'</p>';
  else body+=empty('Only residuals were retained. Original velocities and the full fit are unavailable.')+
    chart('Residuals (m/s)','Elapsed time (d)',bottom,{zero:true});
  body+=readout+compareCanvas('KeplerianModel');
  if(P)body+=`<div class="tools">${select('planet','Fold',phaseOptions,state.planet)} ${focusComponent?.band?check('band',0,'68% orbital band',state.band):''}</div>`+
    (focusComponent?chart('RV (m/s)',phaseLabel(P),fold,{phase:true,zero:true,residuals:foldResiduals,height:432}):
      chart('Residuals (m/s)',phaseLabel(P),foldResiduals,{phase:true,zero:true}))+
    (focusComponent?.band?'<p class="note">Pointwise 16th–84th percentiles for the first fitted-period cycle from the reference epoch. Not a measurement interval.</p>':'')+
    compareCanvas('KeplerianBlock_'+state.planet);
  return section(modelName(m)+' · Radial velocities',body);
}
function periodograms(){
  const m=selected(),r=m.rv;
  if(!r)return empty('No RV series saved for the focus model.');
  const available=[...data.spectra[r.shared],...r.spectra];
  const groups=Array.from(new Set(available.map(s=>s.group)));
  if(!groups.length)return empty('Too few distinct observations for a periodogram.');
  if(!groups.includes(state.group))state.group=groups[0];
  const group=state.group,common=data.spectra[r.shared].filter(s=>s.group===group);
  const spectra=[];
  if(state.spectrum==='rv'){
    const input=common.find(s=>s.source==='input');
    if(input)spectra.push([input,'var(--note)']);
    for(const a of shown()){
      const residual=a.rv?.spectra.find(s=>s.group===group&&s.source==='residual');
      if(residual)spectra.push([residual,color(a.k)]);
    }
  }else{
    r.spectra.filter(s=>s.group===group&&s.source==='activity').forEach((s,i)=>spectra.push([s,color(i)]));
  }
  const win=common.find(s=>s.source==='window');
  if(state.window&&win)spectra.push([win,'var(--ink)']);
  const options=[['rv','RV & residuals']];
  if(available.some(s=>s.source==='activity'))options.push(['activity','Activity']);
  if(!options.some(([id])=>id===state.spectrum)){state.spectrum='rv';return periodograms();}
  const controls=`<div class="tools">${select('group','Instrument',groups.map(v=>[v,v]),group)}${select('spectrum','Series',options,state.spectrum)}${win?check('window',0,'Spectral window',state.window):''}${m.k?check('aliases',0,'Daily & yearly aliases',state.aliases):''}</div>`;
  if(!spectra.length)return controls+empty('No usable series for this selection.');
  const markers=[];
  for(const a of shown())for(let i=1;i<=a.k;i++){
    const P=period(a,i);
    if(P>0){
      markers.push({x:Math.log10(P),label:modelName(a)+' · '+i,c:color(a.k)});
      if(state.aliases&&a===m){
        for(const f of [1/P+1/365.25,Math.abs(1/P-1/365.25),1/P+1,Math.abs(1/P-1)]){
          if(f>0)markers.push({x:-Math.log10(f),label:'alias',c:'var(--note)'});
        }
      }
    }
  }
  if(m.rotation>0)markers.push({x:Math.log10(m.rotation),label:'Rotation',c:'var(--c2)'});
  const fold=state.fold??validPeriod()??spectra[0][0].peak;
  const series=spectra.map(([s,c])=>{
    const y=unpack(s.power),f=s.frequencies?unpack(s.frequencies):null;
    const x=seq(y.length).map(i=>-Math.log10(f?f[i]:s.bounds[0]+i*(s.bounds[1]-s.bounds[0])/(y.length-1)));
    return {name:s.label,x,y,c,width:1.35,dashed:s.source==='window'};
  });
  const local=state.range==='local',center=Math.log10(fold);
  const nearby=local?[center-.025,center+.025]:null;
  const choose=x=>{
    let best=Infinity,P;
    for(const s of series)for(let i=1;i<s.y.length-1;i++){
      const d=Math.abs(s.x[i]-x);
      if(d<best&&s.y[i]>s.y[i-1]&&s.y[i]>=s.y[i+1]){best=d;P=10**s.x[i];}
    }
    state.fold=best<(local ? .003 : .05)?P:10**x;render();
  };
  const folded=shown().filter(a=>a.rv).map((a,j)=>{
    const ids=seq(a.rv.t.length).filter(i=>group==='All'||a.rv.instruments[a.rv.flag[i]]===group);
    return points(a,ids,i=>phase(a.rv.t[i],fold),i=>a.rv.r[i],color(a.k),{diamond:j%2===1});
  });
  return section('Generalised Lomb–Scargle',controls+
    chart('Power','Period (d)',series,{markers,x:nearby,click:choose,log:true,positive:true})+
    `<div class="tools">${buttons('range',[['full','Full range'],['local','Near fold']],state.range)}
    <label class="lbl">Fold (d) <input id="fold" type="number" min="0" step="any" value="${+fold.toPrecision(9)}"></label></div>`+
    '<p class="note">Click near a peak to fold the RV residuals. Dashed markers show fitted periods. Instrument means are refitted at every frequency. '+(spectra.some(([s])=>s.capped)?'Frequency grid capped. ':'')+'Screening only; no correlated-noise significance calibration.</p>'+
    table(['Series','N','Strongest period (d)'],spectra.map(([s,c])=>[swatch(c,s.label),s.n,`<button data-action="fold" value="${s.peak}">${pretty(s.peak)}</button>`]))+
    chart('Residuals (m/s)',phaseLabel(fold),folded,{phase:true,zero:true})+readout);
}

function astrometry(){
  const m=selected(),a=m.astro;
  if(!a)return empty('No portable astrometry for '+modelName(m)+'. Joint sky plots require a saved Gaia fit with scan geometry.');
  const plane=a.planes[state.astro];
  const options=[['r','AL residual'],['observed','Observed AL'],['prediction','Fitted AL'],['orbital','Orbital contribution'],['space','Space motion'],['parallax','Parallax']];
  const compare=state.compareAL||!plane;
  const epochMissions=a.missions.filter(d=>!d.catalogue);
  let scans='',catalogue='';
  for(const d of a.missions){
    if(d.catalogue){
      catalogue=section('Hipparcos catalogue · five-parameter residuals',table(['Coordinate','Residual','1σ'],['α* (mas)','δ (mas)','ϖ (mas)','μα* (mas/yr)','μδ (mas/yr)'].map((v,i)=>[v,...measurement(d.r[i],d.sigma[i])])));
      continue;
    }
    const series=[];
    for(const other of compare?shown():[m]){
      const mission=other.astro?.missions.find(q=>q.name===d.name);
      if(!mission||mission.catalogue)continue;
      // Removing another planet only changes the sky projection, never the full-fit O − C.
      const obs=other.astro.planes[0]?.observations[other.astro.missions.indexOf(mission)];
      const values=state.amType==='r'?(obs?.[state.display]??obs?.native??mission):mission;
      const y=values[state.amType];
      if(!y)continue;
      const times=values.t??seq(y.length);
      const x=values.t?times.map(t=>2000+(t-2451545)/365.25):times;
      const colors=compare?null:values.colors??obs?.native?.colors;
      series.push({name:d.name+(compare?' · '+modelName(other):''),type:'dots',x,y,ids:times.map(v=>d.name+':'+v),
        c:colors?.[0]??color(other.k),colors,alpha:compare ? .76 : 1,
        err:state.amType==='r'?values.sigma:null,info:i=>modelName(other)+' · '+d.name+' · '+(values.t?'JD '+fmt(times[i],5):'Index '+i)+' · '+(state.amType==='r'?plusMinus(y[i],values.sigma?.[i]):fmt(y[i],4))+' mas'});
    }
    const label=state.amType==='r'?'O − C':options.find(v=>v[0]===state.amType)[1];
    scans+=chart(label+' (mas)',d.t?'Epoch (Julian year, TCB)':'Measurement index',series,
      {height:epochMissions.length>1?130:344,zero:state.amType==='r'});
  }
  if(!plane)return scans+readout+catalogue;
  const sky=[],origin=[0,0];
  const trace=(xy,c,extra={})=>({x:xy.map(v=>-v[0]),y:xy.map(v=>v[1]),c,...extra});
  const canBin=plane.observations.some(d=>d.transit);
  if(state.orbitSamples)for(const line of plane.samples)sky.push(trace(line,color(1),{width:.8,alpha:.22}));
  if(m.k)sky.push(trace(plane.xy,'var(--ink)',{name:'Fitted orbit',width:2.2}));
  if(state.landmarks)for(const [peri,asc,desc] of plane.landmarks){
    sky.push(trace([asc,desc],'var(--note)',{dashed:true,width:1.2}),
      trace([origin,peri],'var(--note)',{width:1.2}));
  }
  plane.observations.forEach((d,j)=>{
    const mission=a.missions[j],name=mission.name;
    if(d.polygon){
      sky.push(trace(d.polygon,color(3),{fill:true}),trace([d.center],color(3),{name,type:'dots',size:5,diamond:true}));
      return;
    }
    const v=d[state.display]??d.native;
    if(state.skyErrors&&name!=='Hipparcos IAD'){
      const segments=v.segments.flat(2);
      sky.unshift(trace(segments,color(j),{type:'segments',alpha:.39,width:1.6,
        colors:v.segments.flatMap((pair,i)=>pair.map(()=>v.colors[i]))}));
    }
    const binned=mission.binned||v===d.transit;
    sky.push(trace(v.xy,v.colors[0],{name:name+(binned?' transits':''),type:'dots',colors:v.colors,alpha:j ? .65 : 1,
      ids:v.t.map(t=>name+':'+t),info:i=>name+' · JD '+fmt(v.t[i],5)+' · AL residual '+plusMinus(v.r[i],v.sigma[i])+' mas'}));
  });
  sky.push(trace([origin],'var(--ink)',{name:'Barycentre',type:'dots',cross:true,size:9,info:()=>'Barycentre · (0, 0) mas'}));
  const instruments=a.planes.map((_,i)=>[i,i?'Planet '+i:'Full model']);
  const controls=`<div class="tools">${m.k?select('astro','Orbit',instruments,state.astro):''}
    ${canBin?select('display','Scans',[['native','Native'],['transit','Per transit']],state.display):''}
    ${check('skyErrors',0,'Sky errors',state.skyErrors)}
    ${plane.samples.length?check('orbitSamples',0,'Draws',state.orbitSamples):''}
    ${plane.landmarks.length?check('landmarks',0,'Nodes & periapsis',state.landmarks):''}
    ${select('amType','Along scan',options,state.amType)}
    ${shown().length>1?check('compareAL',0,'Compare models',state.compareAL):''}</div>`;
  const suffix=state.astro?'_planet_'+state.astro:'';
  const rv=m.k?chart('Orbital RV (m/s)','Elapsed time (d)',[{x:plane.t.map(v=>v-plane.t[0]),y:plane.rv,c:color(0)}],{height:180,tracking:'rv',zero:true})+
    `<label class="line"><span class="note">Epoch</span><input type="range" min="0" max="${plane.t.length-1}" value="${state.epoch}" id="epoch"></label>
    <div class="note" id="epochText"></div>`:'';
  return section(modelName(m)+(m.k?' · Primary reflex orbit':' · Barycentric residuals'),controls+
    `<div class="grid"><div>${chart('Δδ (mas)','Δα* (mas)',sky,{height:344,square:true,reverse:true,tracking:'sky'})}</div>
    <div>${scans}</div></div>`+readout+
    '<div class="caption">East is left. The fit supplies the unmeasured cross-scan coordinate. Gaia epochs run from green to blue.'+
    (state.skyErrors?' Sky bars show projected 1σ uncertainties.':'')+
    (state.landmarks&&m.k?' Dotted: line of nodes. Solid: barycentre to periastron, per orbit.':'')+
    (state.orbitSamples?' Draws hold the reference state fixed.':'')+
    (a.missions.some(d=>d.binned)?' Gaia stored as transit means.':'')+'</div>'+
    compareCanvas(...['astrometry_model','gdr4_model','hipparcos_model'].map(n=>n+suffix))+rv)+catalogue;
}
function moveEpoch(){
  if(!$('epoch'))return;
  const plane=selected().astro.planes[state.astro],i=+$('epoch').value;
  state.epoch=i;
  $('epochText').textContent='JD '+fmt(plane.t[i],4)+' TCB  ·  '+fmt(plane.rv[i])+' m/s';
  for(const p of charts)if(p.options.tracking){
    p.cursor=p.options.tracking==='sky'?[-plane.xy[i][0],plane.xy[i][1]]:[plane.t[i]-plane.t[0],plane.rv[i]];draw(p);
  }
}
function correlation(x,y){
  const a=mean(x),b=mean(y);
  let xy=0,xx=0,yy=0;
  for(let i=0;i<x.length;i++){
    const u=x[i]-a,v=y[i]-b;xy+=u*v;xx+=u*u;yy+=v*v;
  }
  return xx&&yy?xy/Math.sqrt(xx*yy):null;
}
function derivedOnly(p){
  // Older snapshots did not retain has_prior for additional parameters.
  return p.derived && !(p.has_prior??/^(Eccentricity|Inc1|Inc2)\b/.test(p.name));
}
function priorBounds(p){
  if(p.fixed!=null||p.prior==='Fixed')return 'Fixed';
  if(derivedOnly(p))return 'Derived';
  if(p.limits?.length!==2||!p.limits.every(num))return '—';
  const bound=x=>Math.abs(x)>0&&Math.abs(x)<.01?x.toExponential(1).replace('.0e','e'):String(+x.toFixed(2));
  const [lo,hi]=p.limits;
  const format=bound(lo)===bound(hi)?pretty:bound;
  return '['+format(lo)+', '+format(hi)+']';
}
function parameterLabel(name,unit){
  if(/^Period \d+$/.test(name))return name+' (d)';
  if(/^(Amplitude|Offset|Jitter) \d+$/.test(name))return name+' (m/s)';
  if(/^(Phase|Longitude|Inclination|Omega) \d+$/.test(name))return name+' (rad)';
  if(/^(Minimum )?Mass \d+$/.test(name))return name+' (M_Jup)';
  if(/^Semi-Major Axis \d+$/.test(name))return name+' (AU)';
  if(/^Jitter (Gaia|Hipp)$/.test(name))return name+' (mas)';
  if(!unit)return name;
  const clean=unit.replace(/^\((.*)\)$/,'$1').replaceAll('$','')
    .replace(/\\frac\{m\}\{s day\}/g,'m/s/d').replace(/\\frac\{m\}\{s\}/g,'m/s')
    .replace(/\\sqrt\{\\mathrm\{m\/s\}\}/g,'√(m/s)');
  return name+' ('+clean+')';
}
function marginal(name,ms){
  const series=ms.map(m=>({name:modelName(m),x:unpack(m.posterior.columns[name]),c:color(m.k)}));
  const [lo,hi]=extent(series,'x'),step=(hi-lo)/42;
  const x=seq(42).map(i=>lo+(i+.5)*step);
  const bars=series.map(s=>{
    const y=Array(42).fill(0);
    for(const val of s.x)y[Math.min(41,Math.floor((val-lo)/step))]+=1/s.x.length/step;
    return {name:s.name,type:'bar',x,y,c:s.c,step,alpha:.52};
  });
  const p=selected().parameters.find(v=>v.name===name);
  let prior='No marginal prior stored';
  if(p?.prior&&!derivedOnly(p)&&Array.isArray(p.limits)&&p.limits.length===2&&p.limits.every(num)){
    const [a,b]=p.limits;
    prior=p.prior+' · ['+pretty(a)+', '+pretty(b)+']';
    const args=p.prargs;
    const density={
      Uniform:v=>1/(b-a),Jeffreys:v=>1/(b-a),LogUniform:v=>1/(v*Math.log(b/a)),
      Normal:v=>Math.exp(-.5*((v-args[0])/args[1])**2-args[2])/(args[1]*Math.sqrt(2*Math.PI)),
      Isotropic:v=>Math.sin(v)/(Math.cos(a)-Math.cos(b))
    };
    if(state.prior&&Object.hasOwn(density,p.prior)&&(p.prior!=='Normal'||args?.length>=3)){
      const y=x.map(v=>v>=a&&v<=b?density[p.prior](v):0);
      if(y.every(num)){bars.push({name:'Prior',x,y,c:'var(--ink)',dashed:true});prior+=' · dashed prior';}
    }
  }
  return '<div>'+chart('Density',parameterLabel(name),bars,{height:192,x:[lo,hi],positive:true})+'<p class="note">'+esc(prior)+'</p></div>';
}
function parameterNames(post){
  const keys=Object.keys(post.columns);
  if(state.coord==='sampled')return post.names.filter(n=>keys.includes(n));
  const physical={lPeriod:'Period',Amp_sin:'Amplitude',Amp_cos:'Amplitude',Ecc_sin:'Eccentricity',Ecc_cos:'Eccentricity',T_0:'Phase'};
  return keys.filter(n=>!keys.includes(physical[n.split(' ')[0]]+' '+n.split(' ').at(-1)));
}
function posterior(){
  return posteriorFigures(selected(),true);
}
function posteriorExplorer(m){
  const post=m.posterior;
  if(!post?.columns)return empty('No posterior draws embedded for '+modelName(m)+'. Use a saved posterior and a positive posterior_samples value.');
  const names=parameterNames(post);
  if(!names.length)return empty('No varying parameters available.');
  if(!names.includes(state.x))state.x=names.find(n=>n==='Period 1')??names[0];
  if(!names.includes(state.y)||state.y===state.x)state.y=names.find(n=>n==='Amplitude 1'&&n!==state.x)??names.find(n=>n!==state.x)??names[0];
  const X=state.x,Y=state.y,pairs=names.map(n=>[n,n]);
  const controls=`<div class="tools">${buttons('coord',[['physical','Physical'],['sampled','Sampled']],state.coord)}
    ${select('x','X',pairs,X)}${select('y','Y',pairs,Y)}${check('prior',0,'Prior',state.prior)}</div>`;
  const having=n=>shown().filter(a=>a.posterior.columns?.[n]);
  const shared=having(X).filter(a=>a.posterior.columns[Y]);
  const series=shared.map(a=>({name:modelName(a),type:'dots',x:unpack(a.posterior.columns[X]),y:unpack(a.posterior.columns[Y]),c:color(a.k),size:1.65,alpha:.18}));
  let html=section(modelName(m)+' · Posterior explorer',controls+'<p class="note">'+shown().map(a=>modelName(a)+' · '+(a.posterior.count??0)+' draws').join(' &nbsp; / &nbsp; ')+'</p>'+
    '<div class="grid">'+marginal(X,having(X))+marginal(Y,having(Y))+'</div>'+
    chart(parameterLabel(Y),parameterLabel(X),series,{height:310})+
    '<p class="caption">Marginal densities use a shared scale per parameter. Priors refer to the focus model. Angular correlations are linear, not circular.</p>');
  html+=`<details id="correlations"><summary>Correlation matrix · ${modelName(m)}</summary><div id="matrix"></div></details>`;
  if(m.notes.length)html+=empty(m.notes.join(' '));
  return html;
}
function matrix(){
  const m=selected(),p=m.posterior,keys=parameterNames(p);
  const rows=keys.map((n,i)=>[esc((i+1)+' · '+n),...keys.map((v,j)=>{
    const rho=correlation(unpack(p.columns[n]),unpack(p.columns[v]));
    const c=rho>=0?color(1):color(2);
    return `<button data-action="corr" value="${i},${j}" style="background:color-mix(in srgb,${c} ${Math.abs(rho)*35}%,var(--paper))" aria-label="${esc(n+' and '+v)}">${fmt(rho)}</button>`;
  })]);
  $('matrix').innerHTML=table(['Parameter',...keys.map((_,i)=>i+1)],rows,'matrix');
}
/* SAMPLING */

function clearPeriod(){state.fold=null;state.range='full';}
document.addEventListener('click',e=>{
  const b=e.target.closest('button[data-action]');
  if(!b)return;
  const v=b.value,key=b.dataset.action;
  switch(key){
    case 'samplingView':{
      const [k,section]=v.split(':');
      if(focus!==+k){focus=+k;resetLocal();}
      state.sampleSection=section;tab='sampling';break;
    }
    case 'parameterSummary':
      state.parameterSummary=v;render();
      $('estimates').querySelector('button[aria-pressed="true"]').focus({preventScroll:true});
      return;
    case 'showTemperatures':state.hiddenTemp.clear();break;
    case 'run':pickRun(+v);break;
    case 'all':visible=new Set(run.models.map(m=>m.k));break;
    case 'pair':pickRun(data.runs.indexOf(run),undefined,true);break;
    case 'tab':tab=v;break;
    case 'view':if(v==='period')tab='period';else state.view=v;break;
    case 'fold':state.fold=+v;break;
    case 'corr':{
      const keys=parameterNames(selected().posterior);
      [state.x,state.y]=v.split(',').map(i=>keys[+i]);
      break;
    }
    case 'download':download(v);return;
    default:state[key]=v;
  }
  render();
});
document.addEventListener('change',e=>{
  const el=e.target,key=el.dataset.check,v=el.value;
  if(el.id==='theme'){document.documentElement.dataset.theme=v;colors.clear();charts.forEach(draw);return;}
  if(el.id==='epoch')return;
  if(key){
    if(key==='model'){
      if(el.checked)visible.add(+v);else if(visible.size>1)visible.delete(+v);
      clearPeriod();
    }else if(key==='temp'){
      if(el.checked)state.hiddenTemp.delete(+v);
      else if(state.hiddenTemp.size<selected().sampling.ladder.beta.length-1)state.hiddenTemp.add(+v);
    }else if(key==='instrument'||key==='component'){
      const set=key==='instrument'?state.hidden:state.removed;
      const item=key==='instrument'?v:+v;
      if(el.checked)set.delete(item);else set.add(item);
    }else state[key]=el.checked;
  }else switch(el.id){
    case 'chooseRun':pickRun(+v);break;
    case 'focus':focus=+v;resetLocal();break;
    case 'baseline':baseline=+v;break;
    case 'planet':case 'astro':state[el.id]=+v;state.epoch=0;break;
    case 'fold':if(num(+v)&&+v>0)state.fold=+v;break;
    default:state[el.id]=v;
  }
  render();
});
document.addEventListener('input',e=>{if(e.target.id==='epoch')moveEpoch();});
document.addEventListener('toggle',e=>{if(e.target.id==='correlations'&&e.target.open)matrix();},true);
window.addEventListener('resize',()=>charts.forEach(draw));
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>{colors.clear();charts.forEach(draw);});
$('target').textContent=data.target;
document.title='EMPEROR · '+data.target;
$('theme').value=document.documentElement.dataset.theme=data.theme;
$('version').textContent=data.runs.length+' run'+(data.runs.length===1?'':'s')+' · Report v1';
const initial=data.runs.findIndex(r=>r.name===data.selected?.[0]);
pickRun(initial<0?data.runs.length-1:initial,data.selected?.[1]);
render();
})();
