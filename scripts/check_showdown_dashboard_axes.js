// Render the embedded dashboard script with sample data in all four x-axis modes.
// This catches browser-side errors without opening a browser or touching a VM.
const fs = require('fs');
const vm = require('vm');

const source = fs.readFileSync(process.argv[2] || 'liars_poker/eval/neural_run_monitor.py', 'utf8');
const script = source.match(/<script>([\s\S]*?)<\/script>/)?.[1];
if (!script) throw Error('Embedded dashboard script missing');
const draws = {gapChart: 0, seatChart: 0, edgeChart: 0};
const elements = new Map();
function element(id) {
  if (!elements.has(id)) {
    const node = {id, value: 'iteration', checked: false, clientWidth: 900,
      style: {}, textContent: '', innerHTML: '', handlers: {},
      addEventListener(event, fn) {this.handlers[event] = fn},
      replaceChildren(...children) {this.children = children},
      append() {},
      getContext() {return {
        scale() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
        stroke() {}, fillText() {}, arc() {draws[id]++}, fill() {},
      }} };
    elements.set(id, node);
  }
  return elements.get(id);
}
const data = {status: {status: 'block_complete', iteration: 2000,
  measured_training_s: 1000, publication_loop: {stage: 'complete', boundary: 2000}},
  queue: {status: 'complete', games_per_seat: 1048576}, gpu: {}, free_gib: 100,
  training: {sampled_claim_edges_by_player: [120000, 80000]},
  training_curve: [
    {iteration: 250, cumulative_sampled_claim_edges: 45000000, edges: [120000, 80000]},
    {iteration: 500, cumulative_sampled_claim_edges: 95000000, edges: [110000, 90000]},
  ], evaluations: [
    {iteration: 250, cumulative_sampled_claim_edges: 45000000, target_p1_win: .44,
      target_p2_win: .45, target_p1_ci95: [.439, .441], target_p2_ci95: [.449, .451],
      exploitability_estimate: .11, low: .108, high: .112, games_per_seat: 1048576},
    {iteration: 500, cumulative_sampled_claim_edges: 95000000, target_p1_win: .46,
      target_p2_win: .465, target_p1_ci95: [.459, .461], target_p2_ci95: [.464, .466],
      exploitability_estimate: .075, low: .073, high: .077, games_per_seat: 1048576},
  ]};
data.comparison = {evaluations: data.evaluations.map(r => ({...r,
  exploitability_estimate: r.exploitability_estimate * 1.1}))};
const bundled = script.includes('let viewBundle=');
const bundle={active:'2v3-hybrid',views:{
 '2v3-hybrid':{...data,selected:'2v3-hybrid',updated_unix:12345},
 '4v2-hybrid':{...data,selected:'4v2-hybrid',updated_unix:12345}}};
let requests=0, pending=null;
element('allocation').value='active';
const context = {document: {getElementById: element, querySelector: element, createElement: () => ({append() {}})},
  window: {devicePixelRatio: 1, addEventListener() {}},
  fetch: async () => {requests++;if(pending)return pending;return {ok:true,json:async()=>bundled?bundle:data}},
  AbortSignal: {timeout: () => null}, setTimeout() {}, console};
vm.runInNewContext(script, context, {timeout: 1000});
setImmediate(async () => {
  for (const mode of ['iteration', 'edges']) {
    element('xAxis').value = mode;
    element('xAxis').handlers.change();
    for (const log of [false, true]) {
      element('logX').checked = log;
      element('logX').handlers.change();
      for (const [id, count] of Object.entries(draws)) {
        if (count === 0) throw Error(`${id} did not render with ${mode}, log=${log}`);
      }
    }
  }
  if(bundled){
    const before=requests;
    element('allocation').value='4v2-hybrid';
    element('allocation').handlers.change();
    if(requests!==before)throw Error('Switching views made a network request');
    if(!element('h1').textContent.endsWith('4v2-hybrid'))throw Error('Switch did not render synchronously');
    let finish;
    pending=new Promise(resolve=>finish=resolve);
    const refresh=context.refresh();
    element('allocation').value='2v3-hybrid';element('allocation').handlers.change();
    finish({ok:true,json:async()=>bundle});await refresh;
    if(!element('h1').textContent.endsWith('2v3-hybrid'))throw Error('Refresh overwrote the selected view');
    element('allocation').value='active';element('allocation').handlers.change();
    if(!element('h1').textContent.endsWith('2v3-hybrid'))throw Error('Active-game selector failed');
    console.log('View switching is synchronous, makes zero requests, and survives an in-flight refresh.');
  }
  console.log('All three charts rendered with update/edge and linear/log x axes.');
});
