// The completion headline must include queued and active follow-up jobs.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('visuals/showdown_meta_dashboard.html','utf8');
const source=html.slice(html.indexOf('function renderScheduledWork'),html.indexOf('function showStorage'));
const nodes=new Map(),el=id=>{if(!nodes.has(id))nodes.set(id,{textContent:''});return nodes.get(id)};
const context={el,num:n=>Number(n).toLocaleString(),JSON};vm.createContext(context);vm.runInContext(source,context);
const d={current:null,status:{stage:'complete'},rotation:{stage:'complete'},followup:{queue:{stage:'solving',seat:0},status:{stage:'cfr',cfr_iteration:4506,cfr_updates:8000},more_meta:{stage:'waiting_for_long_solve',first_round:5,last_round:8}}};
context.renderScheduledWork(d);
assert(el('stage').textContent.includes('extend CFR+'));
assert(el('count').textContent.includes('4,506 / 8,000'));
assert(el('schedule').textContent.includes('5–8'));
d.followup.queue={stage:'complete'};context.renderScheduledWork(d);
assert(el('stage').textContent.includes('Normal meta rounds'));
d.followup.more_meta={stage:'error',first_round:5,last_round:8,error:'Example failure'};context.renderScheduledWork(d);
assert.equal(el('error').textContent,'Example failure');
console.log('Follow-up headline checks passed');
