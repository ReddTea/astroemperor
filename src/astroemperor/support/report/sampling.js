// Sampling uses the same run, model selection, comparison and plot renderer.
function sampling(){
  const m=selected(),d=m.sampling;
  const jump=(k,view,text)=>`<button data-action="samplingView" value="${k}:${view}">${text}</button>`;
  const rows=shown().map(a=>{
    const s=a.sampling,L=s.ladder,C=s.cold,E=s.evidence;
    const params=C?.params??[],ess=params.map(p=>p.ess).filter(num),tau=params.map(p=>p.tau).filter(num);
    const shifts=params.map(p=>p.shift).filter(num);
    const evidence=!E?.path?'Unavailable':!E.complete?'Partial β':!E.fixed?'Adaptive':'Fixed β';
    return [tag(a),jump(a.k,'chain',ess.length?fmt(Math.min(...ess),0):'—'),
      jump(a.k,'chain',tau.length?fmt(Math.max(...tau),1):'—'),
      jump(a.k,'ladder',pretty(L?.drift)),fmt(L?.swap_mean,3),fmt(L?.swap_sd,3),
      jump(a.k,'chain',shifts.length?fmt(Math.max(...shifts),3):'—'),
      jump(a.k,'evidence',evidence)];
  });
  let html=section('Sampling diagnostics',table(['Model','Min ESS ≈','Max τ (steps)','Dβ','Swap mean','Swap SD','Max shift (σ)','Evidence'],rows)+
    '<p class="note">Dβ is the largest absolute log ratio of median interior β between production halves. Swap SD is across adjacent-pair means. Shift compares half-chain medians in pooled standard deviations.</p>');
  const warning=d.reason?[d.reason]:d.warnings;
  if(warning.length)html+='<div class="warning">'+warning.map(esc).join('<br>')+'</div>';
  if(d.reason)return html;
  const nav=buttons('sampleSection',[['ladder','Temperature ladder'],['chain','Cold chain'],['evidence','Evidence']],state.sampleSection);
  html+=`<div class="bar inspect"><h2>${modelName(m)} · ${d.steps.toLocaleString()} steps</h2>${nav}</div>
    <p class="caption">Discard: ${d.discard.toLocaleString()} steps · Thin: ${d.thin} · Unfiltered samples · No posterior clipping</p>`;
  if(state.sampleSection==='chain')return html+coldView(d);
  if(state.sampleSection==='evidence')return html+evidenceView(d);
  return html+ladderView(d)+compareCanvas('rates','beta_ladder','density');
}

function rolling(values,n){
  if(n<=1)return values;
  let total=0;
  return values.map((v,i)=>{
    total+=v;
    if(i>=n)total-=values[i-n];
    return total/Math.min(i+1,n);
  });
}

function ladderView(d){
  const L=d.ladder;
  if(!L)return empty('No aligned temperature history saved.');
  const n=L.beta.length;
  const positive=state.temperature==='T';
  const log=state.stepScale==='log';
  const transform=t=>log?Math.log10(t):t;
  const enabled=seq(n).filter(i=>!state.hiddenTemp.has(i));
  const keys=seq(n).map(i=>check('temp',i,'T'+(i+1),!state.hiddenTemp.has(i),L.colors[i])).join('');
  const controls=`<div class="tools">
    ${buttons('temperature',[['T','Temperature'],['beta','Inverse temperature']],state.temperature)}
    ${buttons('stepScale',[['linear','Linear steps'],['log','Log steps']],state.stepScale)}
    ${select('smooth','Swap / SMD',[[1,'Unsmoothed'],[10,'10 sweeps'],[50,'50 sweeps'],[100,'100 sweeps'],[250,'250 sweeps']],state.smooth)}
    </div><div class="tools">${keys}<button class="quiet" data-action="showTemperatures">Show all</button></div>`;
  const markers=[];
  if(d.discard>0)markers.push({x:transform(d.discard),label:'Burn-in',c:'var(--note)'});
  if(d.freeze>0&&d.freeze!==d.discard)markers.push({x:transform(d.freeze),label:'Freeze',c:color(2)});
  if(L.last_change)markers.push({x:transform(L.last_change),label:'Last β change',c:color(3)});
  const opts={x:[transform(1),transform(Math.max(d.steps,2))],log,markers,height:180};
  const line=(steps,y,i,pair=false)=>({x:steps.map(transform),y,c:L.colors[i],width:1.6,temperature:true,
    name:pair?'T'+(i+1)+'–'+(i+2):'T'+(i+1)});
  const temperatures=enabled.map(i=>{
    const y=L.beta[i].map(v=>!num(v)||v<0?null:positive?(v>0?-Math.log10(v):null):v);
    return line(L.steps,y,i);
  }).filter(s=>s.y.some(num));
  const charts=[];
  if(temperatures.length)charts.push(chart(positive?'Temperature':'Inverse temperature β','Stored step',temperatures,{...opts,logY:positive}));
  else charts.push(empty('Select a finite temperature to display.'));
  if(L.median_log_like){
    const medians=enabled.map(i=>line(L.steps,L.median_log_like[i],i));
    charts.push(chart('Median ln L','Stored step',medians,{...opts,height:230}));
  }else charts.push(empty('No walker medians retained for the hot chains.'));
  for(const [metric,label] of [[L.tsw,'Swap acceptance'],[L.smd,'Swap mean distance']]){
    if(!metric){charts.push(empty(label+' history not recorded.'));continue;}
    const size=Math.max(1,Math.round(+state.smooth/metric.stride));
    const series=enabled.filter(i=>i<n-1).map(i=>line(metric.steps,rolling(metric.values[i],size),i,true));
    if(series.length)charts.push(chart(label,'Stored step',series,{...opts,positive:true}));
  }
  const adjustments=enabled.filter(i=>i<n-1).map(i=>line(L.steps,L.adjustment[i],i,true));
  if(adjustments.length)charts.push(chart('|Δ ln β gap|','Stored step',adjustments,{...opts,positive:true}));
  const bin=Math.max(L.tsw?.stride??1,L.smd?.stride??1);
  return controls+`<p class="note">T1 is the cold chain. Each selector also controls the pair with its hotter neighbour. The β = 0 chain has no finite T, but its ln L is shown. Last β change: ${L.last_change??'none'} · Configured freeze: ${d.freeze??'not recorded'}.</p>
    <p class="caption">β and median ln L sampled every ${L.stride} step(s). Medians are across walkers, including warm-up. Gap changes are bin maxima. Rates are means over up to ${bin} sweep(s) before rolling. Markers use full-resolution histories.</p>`+
    charts.join('')+
    table(['Temperature','Final β','Final T','Mean swap to next'],seq(n).map(i=>{
      const beta=L.beta[i].at(-1);
      return [swatch(L.colors[i],'T'+(i+1)),pretty(beta),beta===0?'∞':beta>0?pretty(1/beta):'—',fmt(L.rates?.[i],4)];
    }))+'<p class="note">Round-trip times require replica identities, which are not stored in these histories.</p>';
}

function coldView(d){
  const C=d.cold;
  if(!C)return empty('No valid time-ordered cold samples.');
  const i=Math.min(+state.param,C.params.length-1),p=C.params[i],name=d.names[i];
  const choices=d.names.map((label,j)=>[j,label]);
  const line=(x,y,name,i,extra={})=>({x,y,name,c:color(i),...extra});
  const summary=table(['Parameter','τ (steps)','ESS ≈','Shift (σ)','Length',...(d.replicates?['Max split R̂']:[])],
    C.params.map((q,j)=>[`<button data-action="param" value="${j}">${esc(d.names[j])}</button>`,
      fmt(q.tau),fmt(q.ess,0),fmt(q.shift,3),!num(q.tau)?'Unknown':q.short?'Below 50τ':'≥ 50τ',
      ...(d.replicates?[fmt(q.rhat,4)]:[])]));
  const estimates=C.sparse
    ? (C.saved_tau?'τ and ESS refer to the original production chain, not this subsample.':'τ and ESS unavailable for irregularly sampled steps.')
    : ('Final τ: '+(C.saved_tau?'stored full-ensemble estimate':'recomputed from diagnostic slots')+'. ESS ≈ retained draws × thinning / τ.');
  let body=`<div class="tools">${select('param','Parameter',choices,i)}</div>
    <p class="note">${C.retained.toLocaleString()} ${C.sparse?'subsampled':'retained'} steps × ${C.walkers} walkers. Trends use ${C.diagnostic_walkers} evenly spaced walker slots. ${estimates} A short chain can make this estimate unreliable.</p>`;
  const tracks=p.traces.map((v,j)=>line(C.trace_steps,v,'Slot '+(1+C.slots[j]),j,{alpha:.7,width:1}));
  body+=chart(parameterLabel(name),'Stored step',tracks,{height:190});
  body+=chart(parameterLabel(name),'Stored step',[line(C.prefix_steps,p.quantiles[1],'Running median · 16–84%',0,
    {low:p.quantiles[0],high:p.quantiles[2]})],{height:175});
  if(p.split){
    const hist=['early','late'].map((k,j)=>line(p.split.centers,p.split[k],j?'Second half':'First half',j,
      {type:'bar',step:p.split.width,alpha:.55}));
    body+=chart('Fraction per bin',parameterLabel(name),hist,{height:175,positive:true});
  }
  if(!C.sparse&&p.taus.some(num)){
    body+='<div class="grid">'+chart('τ (steps)','Stored step',[line(C.tau_steps,p.taus,'Autocorrelation',0)],{height:155,positive:true})+
      chart('ESS ≈','Stored step',[line(C.tau_steps,p.effective,'Effective samples',1)],{height:155,positive:true})+'</div>';
  }
  if(C.likelihood){
    const q=C.likelihood.quantiles;
    const markers=d.discard?[{x:d.discard,label:'Burn-in',c:'var(--note)'}]:[];
    body+=chart('Cold ln L','Stored step',[line(C.likelihood.steps,q[1],'T1 · Walker median · 16–84%',0,
      {low:q[0],high:q[2],c:d.ladder?.colors[0]??color(0),temperature:true})],{markers,height:180});
  }
  body+=summary;
  return body+`<p class="note">${d.replicates?'Rank-normalised split R̂ across '+esc(d.replicates.join(', '))+', maximum over corresponding walker slots.':'Split R̂ needs independent replicate runs, not walkers in one ensemble.'} Angular coordinates use the stored linear convention. Length is a reliability check, not proof of convergence.</p>`;
}

function evidenceView(d){
  const E=d.evidence,ref=reference(),m=selected(),other=ref.sampling?.evidence;
  const saved=`<p class="caption">Saved ln Z: ${plusMinus(z(m),m.stats.evidence?.[1])} · Estimator: ${esc(m.estimator??'not recorded')}. Diagnostics never replace this value.</p>`;
  if(!E?.path)return saved+empty(E?.reason??'No retained temperature likelihoods.');
  const label=!E.complete?'Partial log ratio':!E.fixed?'Exploratory log ratio':'ln Z';
  let body=saved;
  if(!E.complete||!E.fixed)body+=`<div class="warning">${!E.complete?'The prior endpoint is missing. These are partial log ratios, not full evidence. ':''}${!E.fixed?'The ladder moved; per-step bridge gaps and TI are descriptive only. No stationary uncertainty or model preference is inferred.':''}</div>`;
  body+=table(['Diagnostic',label,'Error estimate'],[['Bridge SS',...measurement(E.ss,E.ss_error)],['TI · PCHIP',...measurement(E.ti,E.ti_error)]]);
  const paths=([1,2]).map((k,i)=>({x:E.path.map(row=>row[0]),y:E.path.map(row=>row[k]),name:i?'TI':'SS',c:color(i)}));
  body+=chart(label,'Stored step',paths,{height:215});
  if(m!==ref&&other?.path){
    if(E.beta.at(-1)===other.beta.at(-1)&&comparable(m,ref)&&
       E.path.length===other.path.length&&E.path.every((r,i)=>r[0]===other.path[i][0])&&
       d.discard===ref.sampling.discard&&d.thin===ref.sampling.thin){
      const exact=E.complete&&other.complete&&E.fixed&&other.fixed;
      if(!exact)body+=empty('Exploratory differences only. A moving ladder or partial β interval prevents a reliable Bayes-factor interpretation.');
      body+=chart(exact?'Δln Z':'Δ log ratio','Stored step',paths.map((s,i)=>({...s,name:s.name+' · '+modelName(m)+' − '+modelName(ref),
        y:s.y.map((v,j)=>v-other.path[j][i+1])})),{zero:true,height:160});
    }else body+=empty('Difference paths need comparable observations, aligned production windows and matching β endpoints.');
  }
  const means={x:E.beta,y:E.mean_like,c:'var(--note)'};
  const points=E.beta.map((beta,i)=>({x:[beta],y:[E.mean_like[i]],type:'dots',size:4.5,
    c:d.ladder.colors[i],temperature:true,name:'T'+(i+1)}));
  body+=chart('Mean ln L','Mean inverse temperature β',[means,...points],{height:190});
  body+=section('Contribution by temperature interval',table(['Cold β','Hot β','Bridge SS','PCHIP TI'],
    E.ss_intervals.map((v,i)=>[swatch(d.ladder.colors[i],pretty(E.beta[i])),
      swatch(d.ladder.colors[i+1],pretty(E.beta[i+1])),fmt(v,4),fmt(E.ti_intervals[i],4)])));
  body+=section('Burn-in sensitivity',table(['Discard','Bridge SS','PCHIP TI','Ladder'],
    E.sensitivity.map(([pct,ss,ti,moving])=>[pct+'%',fmt(ss,4),fmt(ti,4),moving?'Adaptive':'Fixed']))+
    '<p class="note">Recomputed with the selected thinning. Invalid or too-short windows are omitted. Adaptive rows are exploratory. Intervals use mean β for display.</p>');
  return body;
}
