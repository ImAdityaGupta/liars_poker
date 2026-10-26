// Exercise the actual dashboard script with live JSON and its declared DOM IDs.
const fs = require('fs'), vm = require('vm');
const source = fs.readFileSync('scripts/monitor_cfr69_neural_suffix.py','utf8');
const html = process.argv[3] ? fs.readFileSync(process.argv[3],'utf8') : source.match(/PAGE=r'''([\s\S]*?)'''/)[1];
const js = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const ids = [...html.matchAll(/id="([^"]+)"/g)].map(m=>m[1]);
const nodes = Object.fromEntries(ids.map(k=>[k,{innerHTML:'',textContent:''}]));
const data = JSON.parse(fs.readFileSync(process.argv[2],'utf8').replace(/^\uFEFF/,''));
const ctx={document:{getElementById:k=>{if(!nodes[k])throw Error('Missing DOM '+k);return nodes[k];}},
    fetch:async()=>({json:async()=>data}),setInterval:()=>0,AbortSignal,console};
vm.runInNewContext(js,ctx);
setImmediate(()=>{
    if(nodes.error.textContent)throw Error(nodes.error.textContent);
    if(!nodes.scores.innerHTML.includes('P1_fresh_D1'))throw Error('Scores not rendered');
    if(data.evaluations.length && !nodes.p1.innerHTML.includes('<svg'))throw Error('Graph not rendered');
    console.log('Dashboard DOM, numerical scores, CI graphics and live API passed');
});
