// Render the live dashboard logic with DOM/Plotly stubs; catch missing-field errors.
const vm=require('node:vm');
const fs=require('node:fs');
(async()=>{
  const base='http://localhost:18810';
  const html=await (await fetch(base)).text();
  const live=await (await fetch(base+'/api/state')).json();
  const local=fs.readFileSync('scripts/monitor_pbs_dense_data.py','utf8');
  const scripts=[html,local].map(text=>[...text.matchAll(/<script>([\s\S]*?)<\/script>/g)].at(-1)[1]);
  for(const script of scripts)for(const data of [{now:Date.now()/1000},live,{...live,d1:{queue:{kind:'waiting_for_matrix'},status:{}}}]){
    const elements=new Map();let plots=0;
    const element=()=>({value:'',textContent:'',innerHTML:'',append(){},replaceChildren(){},after(){}});
    const context={document:{createElement:element,querySelector:element,getElementById(id){if(!elements.has(id))elements.set(id,{...element(),value:id==='axis'?'targets':''});return elements.get(id);}},
      Plotly:{react(){plots++;}},fetch:async()=>({json:async()=>data}),setInterval(){},console};
    vm.runInNewContext(script,context);await new Promise(resolve=>setImmediate(resolve));
    if(elements.get('stage').textContent==='Dashboard error')throw new Error(elements.get('detail').textContent);
    const expected=data.recursive_matches?.status?6:4;
    if(plots!==expected)throw new Error('Expected '+expected+' plot renders, got '+plots);
    if(data.current_evaluation){
      if(!elements.get('stage').textContent.includes('Evaluating fit'))throw new Error('Evaluation not labelled');
      if(elements.get('totals').innerHTML.includes('Training hours (including opening)'))throw new Error('Evaluation counted as training');
    }else if(data.opening_progress){
      if(!elements.get('phase').textContent.includes('estimated remaining'))throw new Error('Opening ETA missing');
      if(!elements.get('totals').innerHTML.includes('including opening'))throw new Error('Opening time excluded');
    }
    for(const axis of ['hours','fit','targets']){elements.get('axis').value=axis;elements.get('axis').onchange();}
  }
  console.log('Dashboard renders empty and live state, all axes; no missing-field errors.');
})().catch(e=>{console.error(e);process.exit(1);});
