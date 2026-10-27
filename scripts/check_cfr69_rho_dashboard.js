const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[2],'utf8').replace(/^\uFEFF/,''),data=JSON.parse(fs.readFileSync(process.argv[3],'utf8').replace(/^\uFEFF/,''));
const canvas=new Proxy({},{get:()=>()=>{}});
const nodes=Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],{innerHTML:'',textContent:'',value:'',style:{},clientWidth:1100,getContext:()=>canvas}]));
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const context={document:{getElementById:k=>{if(!nodes[k])throw Error('Missing DOM '+k);return nodes[k]}},window:{devicePixelRatio:1},fetch:async()=>({ok:true,json:async()=>data}),setTimeout:()=>0,AbortSignal,console};
vm.createContext(context);vm.runInContext(script,context);
setImmediate(()=>{
    if(nodes.error.textContent.startsWith('Dashboard connection:'))throw Error(nodes.error.textContent);
    if(!nodes.scores.innerHTML.includes('S 13500'))throw Error('Missing baseline');
    const score=html.includes('MU SERIES')?{p1_win:.48,p1_win_ci95:[.477,.483],games:65536}:{p2_win:.48,p2_win_ci95:[.477,.483],games:65536};
    data.baseline_early=score;data.rounds=[{tag:'RHO01',final:{D1:score},optimized:score,curve:[{update:2000,...score}]}];
    context.fixture=data;vm.runInContext('render(fixture)',context);
    if(!nodes.diagnostics.innerHTML.includes('48.0000%'))throw Error('Missing diagnostic numbers');
    if(!nodes.scores.innerHTML.includes('47.7000%'))throw Error('Missing CI');
    console.log('Live state, DOM, empty and completed graphs, numerical scores and CIs passed');
});
