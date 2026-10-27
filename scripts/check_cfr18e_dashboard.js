const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[2],'utf8').replace(/^\uFEFF/,''),data=JSON.parse(fs.readFileSync(process.argv[3],'utf8').replace(/^\uFEFF/,''));
const nodes=Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],{innerHTML:'',textContent:'',style:{}}]));
nodes.axis.value='iteration';nodes.logx.checked=true;
const context={document:{getElementById:k=>{if(!nodes[k])throw Error('Missing DOM '+k);return nodes[k]}},fetch:async()=>({ok:true,json:async()=>data}),setTimeout:()=>0,console};
vm.createContext(context);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
setImmediate(()=>{
 if(nodes.error.textContent)throw Error(nodes.error.textContent);
 data.evaluations=[{policy_kind:'o4',iteration:100,measured_training_min:1,cumulative_roots_per_player:51200,exploitability:.02,p_first:.51,p_second:.51,evaluation_s:30}];
 context.fixture=data;vm.runInContext('render(fixture)',context);
 if(!nodes.scores.innerHTML.includes('51.0000%')||!nodes.latest.textContent.includes('0.020000'))throw Error('Exact score missing');
 for(const axis of ['iteration','measured_training_min','roots']){nodes.axis.value=axis;vm.runInContext('draw()',context);if(!nodes.plot.innerHTML.includes('<circle'))throw Error('Graph missing for '+axis);}
 console.log('Dashboard rendering, numeric scores and all three graph axes passed.');
});
