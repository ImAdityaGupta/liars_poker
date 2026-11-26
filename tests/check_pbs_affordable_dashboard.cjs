const vm = require('node:vm'), assert = require('node:assert/strict');
(async () => {
  const html = await (await fetch('http://localhost:18810/')).text();
  const live = await (await fetch('http://localhost:18810/api/state')).json();
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  for (const payload of [{}, live]) {
    const elements = {}, plots = [];
    const context = vm.createContext({document:{getElementById:id=>elements[id] ||= {}},
      fetch:async()=>({json:async()=>payload}),setInterval:()=>{},Plotly:{react:(...args)=>plots.push(args)}});
    vm.runInContext(script,context);await new Promise(r=>setImmediate(r));
    assert.notEqual(elements.stage.textContent,'Connection error');
    assert.ok(!elements.detail.textContent.includes('undefined'));
    assert.ok(plots.every(p=>p[3].scrollZoom && p[2].dragmode==='zoom'));
    if(payload.study){assert.equal(plots.length,3);assert.ok(!elements.studytable.innerHTML.includes('undefined'));assert.match(elements.refined.textContent,/A011/);}
  }
  console.log('Live affordable dashboard renders, handles missing data, and enables zoom.');
})().catch(e=>{console.error(e);process.exit(1)});
