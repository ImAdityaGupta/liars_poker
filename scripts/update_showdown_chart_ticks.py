"""Apply the same adaptive tick generator to the two embedded chart renderers."""
from pathlib import Path

HELPER=r'''
function axisTicks(lo,hi,pixels){
 const ticks=[];if(!(lo>0&&hi>lo))return ticks;
 if(hi/lo>=10){
  for(let e=Math.floor(Math.log10(lo));e<=Math.ceil(Math.log10(hi));e++)for(let m=1;m<=9;m++){
   const value=m*10**e;if(value>=lo&&value<=hi)ticks.push({value,major:[1,2,5].includes(m),step:10**e});
  }
 }else{
  const wanted=(hi-lo)/Math.max(4,Math.floor(pixels/85)),unit=10**Math.floor(Math.log10(wanted));
  const step=[1,2,2.5,5,10].map(v=>v*unit).find(v=>v>=wanted),minor=step/5;
  for(let i=Math.ceil(lo/minor);i<=Math.floor(hi/minor)&&ticks.length<200;i++)ticks.push({value:i*minor,major:i%5===0,step});
 }
 return ticks;
}
function tickLabel(value,step,percent=false){
 const scale=percent?100:value>=1e9?1e-9:value>=1e6?1e-6:value>=1e3?1e-3:1;
 const suffix=percent?'%':value>=1e9?'B':value>=1e6?'M':value>=1e3?'k':'';
 const digits=Math.max(0,Math.min(10,-Math.floor(Math.log10(step*scale))+1));
 return Number((value*scale).toFixed(digits)).toLocaleString(undefined,{maximumFractionDigits:digits})+suffix;
}
'''

p=Path('liars_poker/eval/neural_run_monitor.py');s=p.read_text(encoding='utf-8')
s=s.replace('function niceLogBounds',HELPER+'\nfunction niceLogBounds',1)
begin=s.index(' function grid(lo,hi,axis)');end=s.index(" grid(ymin,ymax,'y')",begin)
s=s[:begin]+''' const tickInfo={};
 function grid(lo,hi,axis){const ticks=axisTicks(lo,hi,axis==='x'?width-118:height-94);tickInfo[axis]=ticks.filter(t=>t.major).map(t=>tickLabel(t.value,t.step,axis==='y'&&kind==='percent'));for(const {value:v,major,step} of ticks){ctx.strokeStyle=major?'#40516a':'#26364d';ctx.lineWidth=major?1:.65;ctx.beginPath();if(axis==='y'){ctx.moveTo(76,Y(v));ctx.lineTo(width-22,Y(v))}else{ctx.moveTo(X(v),12);ctx.lineTo(X(v),height-52)}ctx.stroke();if(major){ctx.fillStyle='#c0cde0';ctx.font='11px system-ui';if(axis==='y')ctx.fillText(tickLabel(v,step,kind==='percent'),28,Y(v)+4);else{ctx.textAlign='center';ctx.fillText(tickLabel(v,step),X(v),height-34);ctx.textAlign='left'}}}}
'''+s[end:]
s=s.replace("grid(xmin,xmax,'x');ctx.fillStyle", "grid(xmin,xmax,'x');canvas.dataset.ticks=JSON.stringify(tickInfo);ctx.fillStyle",1)
p.write_text(s,encoding='utf-8')
p=Path('visuals/showdown_meta_dashboard.html');s=p.read_text(encoding='utf-8')
s=s.replace('function chart(rows,seat){',HELPER+'\nfunction chart(rows,seat){',1)
begin=s.index('  const fmtRoot=');end=s.index('  ctx.save();ctx.beginPath();ctx.rect',begin)
s=s[:begin]+'''  ctx.font='12px system-ui';
  const tickInfo={};
  for(const axis of ['x','y']){
    const ticks=axisTicks(axis==='x'?xmin:viewYMin,axis==='x'?xmax:viewYMax,axis==='x'?right-left:bottom-top);
    tickInfo[axis]=ticks.filter(t=>t.major).map(t=>tickLabel(t.value,t.step,axis==='y'));
    for(const {value:v,major,step} of ticks){
      ctx.strokeStyle=major?'#52657e':'#2a3b53';ctx.lineWidth=major?1.15:.65;ctx.beginPath();
      if(axis==='x'){ctx.moveTo(X(v),top);ctx.lineTo(X(v),bottom)}else{ctx.moveTo(left,Y(v));ctx.lineTo(right,Y(v))}ctx.stroke();
      if(major){ctx.fillStyle='#c6d2e2';if(axis==='x'){ctx.textAlign='center';ctx.fillText(tickLabel(v,step),X(v),bottom+20);ctx.textAlign='left'}else ctx.fillText(tickLabel(v,step,true),25,Y(v)+4)}
    }
  }
  canvas.dataset.ticks=JSON.stringify(tickInfo);
'''+s[end:]
p.write_text(s,encoding='utf-8')
