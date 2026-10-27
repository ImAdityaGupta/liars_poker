const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[2],'utf8').replace(/^\uFEFF/,''),data=JSON.parse(fs.readFileSync(process.argv[3],'utf8').replace(/^\uFEFF/,''));
const nodes=Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],{innerHTML:'',textContent:'',style:{}}]));
const context={document:{getElementById:k=>{if(!nodes[k])throw Error('Missing DOM '+k);return nodes[k]}},fetch:async()=>({ok:true,json:async()=>data}),setTimeout:()=>0,console};
vm.createContext(context);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
setImmediate(()=>{
 if(nodes.error.textContent)throw Error(nodes.error.textContent);
 data.rows[0].metrics.two={p1_win:.45,p1_win_ci95:[.447,.453],games:65536,reach_p2_second:{mean:.2,ci95:[.19,.21]}};
 data.rows[0].paired.two_minus_D1={mean:-.02,ci95:[-.023,-.017]};context.fixture=data;vm.runInContext('render(fixture)',context);
 if(!nodes.scores.innerHTML.includes('45.0000%')||!nodes.scores.innerHTML.includes('44.7000%'))throw Error('Score/CI missing');
 if(!nodes.paired.innerHTML.includes('-2.0000%'))throw Error('Paired sign missing');
 const active=data.rows.find(r=>r.target===data.status.target);
 active.timing={wall_seconds:5400,session_seconds:780,new_roots:6536,reused_roots:13682,roots_per_minute:502.77,restarted:true};
 vm.runInContext('render(fixture)',context);
 if(!nodes.elapsed.textContent.includes('90.0 min'))throw Error('Total elapsed must include earlier sessions');
 if(!nodes.rate.textContent.includes('502.8 roots/min')||!nodes.rate.textContent.includes('since restart'))throw Error('Rate units/restart scope unclear');
 if(!nodes.session.textContent.includes('13.0 min')||!nodes.session.textContent.includes('13,682'))throw Error('Session/reused counts missing');
 console.log('Live and populated dashboard, P1 scores, CIs and paired signs passed');
});
