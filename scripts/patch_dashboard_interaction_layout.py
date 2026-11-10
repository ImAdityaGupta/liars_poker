"""One-off source migration for the dashboard zoom repair."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
p = root / 'visuals/showdown_meta_dashboard.html'
s = p.read_text(encoding='utf-8')
s = s.replace(' onclick="location.reload()"', '')
s = s.replace('(log1p keeps the zero-work baseline visible)', '(zero-work baselines are horizontal reference lines)')
s = s.replace("rootCount=r=>(2*r.iteration-(r.target===0?0:1))*131072000", "rootCount=r=>Math.max(0,2*r.iteration-(r.target===0?0:1))*131072000")
s = s.replace("const defaults=[0,maxRoot,ymin,ymax]", "const positiveRoots=valid.map(rootCount).filter(v=>v>0);\n  const defaults=[Math.min(...(positiveRoots.length?positiveRoots:[1e6]))/1.2,maxRoot*1.2,ymin,ymax]")
s = s.replace('Math.log10(1+Math.max(0,v))', 'Math.log10(v)')
s = s.replace('Math.log10(1+v)', 'Math.log10(v)')
s = s.replace('10**z-1', '10**z').replace('10**v-1', '10**v')
s = s.replace('x0=Math.max(0,x0)', 'x0=Math.max(Number.MIN_VALUE,x0)')
s = s.replace('  for(const stronger of [false,true]){', '''  ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
  for(const baseline of valid.filter(r=>r.iteration===0)){
    ctx.strokeStyle=baseline.strong?'#fb923c':'#38bdf8';ctx.globalAlpha=.5;ctx.setLineDash([3,5]);
    ctx.beginPath();ctx.moveTo(left,Y(baseline.win_rate));ctx.lineTo(right,Y(baseline.win_rate));ctx.stroke();
  }
  ctx.globalAlpha=1;ctx.setLineDash([]);
  for(const stronger of [false,true]){''')
s = s.replace('valid.filter(r=>r.strong===stronger)', 'valid.filter(r=>r.strong===stronger&&r.iteration>0)')
s = s.replace("  ctx.fillStyle='#d2dceb'", "  ctx.restore();\n  ctx.fillStyle='#d2dceb'")
# For narrow log domains use evenly numbered ticks, still positioned logarithmically.
start = s.index('  for(let e=Math.floor(Math.log10(viewYMin))')
end = s.index('  ctx.save();ctx.beginPath();ctx.rect', start)
s = s[:start] + '''  const span=viewYMax-viewYMin,unit=10**Math.floor(Math.log10(span/5)),step=[1,2,5,10].map(m=>m*unit).find(v=>v>=span/5),minor=step/5;
  for(let i=Math.ceil(viewYMin/minor);i*minor<=viewYMax;i++){
    const v=i*minor,major=i%5===0,yy=Y(v);
    ctx.strokeStyle=major?'#52657e':'#2a3b53';ctx.lineWidth=major?1.15:.65;
    ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(right,yy);ctx.stroke();
    if(major){ctx.fillStyle='#c6d2e2';ctx.fillText((100*v).toFixed(Math.max(1,-Math.floor(Math.log10(step*100))))+'%',25,yy+4)}
  }
''' + s[end:]
p.write_text(s, encoding='utf-8')

p = root / 'liars_poker/eval/neural_run_monitor.py'
s = p.read_text(encoding='utf-8')
s = s.replace(' for(const s of series){const ps=', ' ctx.save();ctx.beginPath();ctx.rect(82,36,width-118,height-94);ctx.clip();\n for(const s of series){const ps=')
s = s.replace('\n}\nfunction adjustChart', '\n ctx.restore();\n}\nfunction adjustChart')
p.write_text(s, encoding='utf-8')
