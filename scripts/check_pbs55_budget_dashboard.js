// Render the dashboard against real API data and a completed comparison fixture.
const fs=require('fs'), vm=require('vm'), assert=require('assert');
const source=fs.readFileSync('scripts/monitor_pbs55_weighted.py','utf8');
const script=source.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const ids=[...source.matchAll(/id="([^"]+)"/g)].map(m=>m[1]);
const elements=Object.fromEntries(ids.map(id=>[id,{value:'time',checked:false,selectedOptions:[{text:'Training hours'}]}]));
const data=JSON.parse(fs.readFileSync(process.argv[2],'utf8').replace(/^\uFEFF/,''));
const plots=[];
const context={document:{getElementById:id=>{assert(elements[id],`Missing element ${id}`);return elements[id]}},
    Plotly:{react:(...args)=>plots.push(args)},fetch:async()=>({json:async()=>data}),setInterval:()=>0,console};
vm.createContext(context);vm.runInContext(script,context);
(async()=>{
    await new Promise(resolve=>setImmediate(resolve));
    assert(!elements.state.textContent.startsWith('Connection error'),elements.state.textContent);
    const seat={games:128,win_percent:48,ci95:[46,50]};
    data.search_budget_comparison={status:{kind:'comparison_complete_training_paused'},
        config:{budgets:[128,256,512,1024,2048,4096]},
        evaluations:[128,256,512,1024,2048,4096].map(updates=>({updates,seats:[seat,seat],balanced_win_percent:48,balanced_ci95:[47,49],seconds:90})),
        paired:[{candidate_updates:2048,baseline_updates:1024,seats:[{delta_pp:1,ci95:[-1,3]},{delta_pp:2,ci95:[0,4]}],balanced_delta_pp:1.5,balanced_ci95:[0,3]}]};
    await vm.runInContext('refresh()',context);
    assert(!elements.state.textContent.startsWith('Connection error'),elements.state.textContent);
    assert(elements.budgetrows.innerHTML.includes('4096'));
    assert(elements.budgetpairs.innerHTML.includes('1.500'));
    assert(plots.some(p=>p[0]==='budgetplot'&&p[1][0].x.length===6&&p[2].xaxis.tickvals.length===6));
    data.leaf_refresh_comparison={status:{kind:'leaf_refresh_pool_start',label:'4096 / refresh4',pool:0,total:256,completed:40},
        config:{followup:'Exploratory longer search'},
        evaluations:[{label:'4096 / refresh1',games_per_seat:512,seats:[seat,seat],balanced_win_percent:48,balanced_ci95:[47,49],seconds:1200}],
        paired:[{candidate_label:'4096 / refresh4',games_per_seat:128,seats:[{delta_pp:1,ci95:[-1,3]},{delta_pp:2,ci95:[0,4]}],balanced_delta_pp:1.5,balanced_ci95:[0,3]}]};
    await vm.runInContext('refresh()',context);
    assert(!elements.state.textContent.startsWith('Connection error'),elements.state.textContent);
    assert(elements.refreshrows.innerHTML.includes('4096 / refresh1'));
    assert(elements.refreshpairs.innerHTML.includes('1.500'));
    assert(elements.refreshstate.textContent.includes('40/256'));
    assert(plots.some(p=>p[0]==='refreshplot'&&p[2].xaxis.type==='category'&&p[3].scrollZoom));
    data.evaluation_progress={round:52,label:'final',training_seconds:8700,cumulative_targets:9000,updates:4096,
        seats:[seat,seat],balanced_win_percent:48,balanced_ci95:[47,49],seconds:300,
        paired_vs_start:{games_per_seat:128,seats:[{delta_pp:1,ci95:[-1,3]},{delta_pp:2,ci95:[0,4]}],balanced_delta_pp:1.5,balanced_ci95:[0,3]}};
    await vm.runInContext('refresh()',context);
    assert(!elements.state.textContent.startsWith('Connection error'),elements.state.textContent);
    assert(elements.rows.innerHTML.includes('final (partial)'));
    assert(elements.learningpairs.innerHTML.includes('1.500'));
    console.log('Dashboard renders live data, completed comparisons and partial learning evaluation.');
})().catch(e=>{console.error(e);process.exitCode=1});
