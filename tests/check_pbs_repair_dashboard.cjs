const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync('scripts/pbs_repair_dashboard.html','utf8');
assert.ok(!html.includes('\u00c2')&&!html.includes('\ufffd'),'UTF-8 text corrupted');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
(async()=>{
  for(const payload of [{},{alive:false,completed:55,target:16,opening_saved:true,phase:'candidate16',
    queue:{stage:'failed'},status:{kind:'failed',error:'torch.OutOfMemoryError: example'},error:'torch.OutOfMemoryError: example',
    scores:{'learned_gsg_o4096_m2048_v2 / H152 / P1':{n:14,win_percent:49.9,ci95:[47.9,51.9]}},
    rows:[{index:38,arm:'half512',call_probability:.2}]},
    {alive:true,status:{kind:'repair_solve',update:64,updates:2048,opponent:'H152',seat:1,index:13},phase:'candidate16'}]){
    const elements={},plots=[];
    const context=vm.createContext({document:{getElementById:id=>elements[id]??={addEventListener(){},open:true}},
      fetch:async()=>({ok:true,json:async()=>payload}),setInterval(){},
      Plotly:{react:(...v)=>plots.push(v),relayout(){}}});
    vm.runInContext(script,context);await new Promise(r=>setImmediate(r));
    assert.equal(elements.connection.textContent,'Connected');
    for(const id of ['activity','detail','scoretable','queue'])assert.ok(!String(elements[id].textContent||elements[id].innerHTML).includes('undefined'),id);
    assert.ok(plots.length>=2);
    for(const p of plots){assert.ok(p[2].xaxis.title.text);assert.ok(p[2].yaxis.title.text);assert.equal(p[2].dragmode,'zoom');assert.ok(p[3].scrollZoom)}
    if(payload.completed){assert.equal(elements.games.textContent,'55');assert.match(elements.failure.textContent,/CUDA/);assert.match(elements.scoretable.innerHTML,/49.90%/)}
  }
  console.log('Dashboard: empty, failed and running states; labelled axes; CI and zoom controls passed.');
})().catch(e=>{console.error(e);process.exit(1)});
