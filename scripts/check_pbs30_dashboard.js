const fs=require('fs'),vm=require('vm'),cp=require('child_process');
const html=process.argv[2]?fs.readFileSync(process.argv[2],'utf8'):cp.execFileSync('python',['scripts/render_pbs30_monitor.py'],{encoding:'utf8'});
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const ids=new Set([...html.matchAll(/id="([^"]+)"/g)].map(m=>m[1]));const elements={};let plots=0;
for(const id of ids)elements[id]={value:'time',checked:false,selectedOptions:[{text:'Training hours'}]};
const payload={status:{kind:'evaluation_progress',round:1,utc:'now'},active:{round:1,training_seconds:200,targets:100},
training:[{round:1,training_seconds:200,cumulative_targets:100,fit:{rmse:{all:.1,early:.2,middle:.1,late:.05}}}],
evaluations:[{round:1,training_seconds:200,label:'learning',updates:512,particles:128,seats:[{games:64,win_percent:45,ci95:[33,57]},null],gap_percent:null,gap_ci95:null}],events:[],queue:{kind:'waiting',jobs:[{round:61,opponent:'d1',games:8192}]}};
const context=vm.createContext({document:{getElementById(id){if(!ids.has(id))throw Error('Unknown element '+id);return elements[id]}},
Plotly:{react(id,data,layout,config){if(!ids.has(id))throw Error(id);if(!config.scrollZoom)throw Error('Zoom disabled');plots++}},
fetch:async()=>({json:async()=>payload}),setInterval(){},console});
vm.runInContext(script,context);setTimeout(()=>{vm.runInContext('showQueue()',context);if(!elements.queue.textContent.includes('8,192'))throw Error('Queue not rendered');for(const mode of ['time','targets','round']){elements.axis.value=mode;elements.axis.onchange();}
elements.logx.checked=true;elements.logx.onchange();if(plots<12)throw Error('Missing charts');console.log('PBS30 dashboard passed partial-data, axis, and zoom configuration checks');},20);
