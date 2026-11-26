// Exercise refresh with missing data and real-shaped results, without a browser.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const source = fs.readFileSync('scripts/monitor_pbs_gsg.py', 'utf8');
const script = source.match(/<script>([\s\S]*?)<\/script>/)[1];
(async () => {
  for (const payload of [{}, {alive: true, status: {kind: 'final_solve', update: 16, updates: 512, seconds: 35},
    results: {completed: 2, total: 256, scores: {H152: {'0': {n: 2, win_percent: 50, ci95: [45,55]}, '1': null}},
      curves: {H152: {'0': [{n: 2, win_percent: 50, ci95: [45,55]}], '1': []}}}, topology: {edges: 2048468, stages: []}}]) {
    const elements = {}, plots = [];
    const context = vm.createContext({document: {getElementById: id => elements[id] ||= {}},
      fetch: async () => ({json: async () => payload}), setInterval: () => {},
      Plotly: {react: (...args) => plots.push(args)}});
    vm.runInContext(script, context);
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(plots.length, 2);
    assert.notEqual(elements.stage.textContent, 'Connection error');
    assert.ok(!elements.detail.textContent.includes('undefined'));
    assert.ok(plots.every(p => p[3].scrollZoom && p[2].dragmode === 'zoom'));
    assert.ok(plots.every(p => p[2].xaxis.title.text.includes('evaluation trajectories')));
    assert.ok(plots.every(p => p[2].yaxis.title.text.includes('GSG win rate')));
    assert.ok(elements.sampleWarning.textContent.includes('SELECTED SAMPLE'));
  }
  console.log('Dashboard refresh, null data and zoom controls passed');
})();
