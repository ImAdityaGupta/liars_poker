const fs=require('fs'),vm=require('vm'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,'six_frontier_dashboard.html'),'utf8');
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements=new Map();
const data={utc:'test',status:{stage:'matrix_fitting'},queue:{stage:'fit'},labels:[],results:[{policy:'refit200',opponent:'source2580',n:0,n_by_seat:[8,0],scores:[{win_percent:51,ci95:[49,53]},{}],balanced:null,balanced_ci95:null}],fits:[],disk_free_gib:200,
 matrix_selection:{selected:{name:'e65536_u512_warm'},original_weighted_rmse:.25,covered_frontier_fraction:.95,
 arms:[{name:'e65536_u512_warm',weighted_rmse:.21,reduction_percent:16,changed_claims:[10]}]}};
const context={document:{getElementById:id=>{if(!elements.has(id))elements.set(id,{});return elements.get(id)}},
 fetch:async()=>({ok:true,json:async()=>data}),setInterval:()=>0};
vm.runInNewContext(code,context);
setImmediate(()=>{if(elements.get('error').textContent)throw Error(elements.get('error').textContent);
 if(!elements.get('selection').innerHTML.includes('Warm + augmented'))throw Error('Selection not rendered');
 if(!elements.get('scores').innerHTML.includes('8 / 0'))throw Error('Partial-seat progress not rendered');
 console.log('Dashboard fetch and selection rendering passed.');});
