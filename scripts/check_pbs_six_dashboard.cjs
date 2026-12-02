// Render the dashboard script against saved API data without a browser or GPU.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

async function check(payload, label) {
  const elements = new Map();
  const document = {querySelector(selector) {
    if (!elements.has(selector)) elements.set(selector, {
      value: '', checked: false, innerHTML: '', textContent: ''
    });
    return elements.get(selector);
  }};
  let plots = 0;
  const context = vm.createContext({document, console,
    Plotly: {react() {plots++;}}, setInterval() {},
    fetch: async () => ({ok: true, json: async () => payload})});
  const html = fs.readFileSync(__dirname + '/pbs_six_dashboard.html', 'utf8');
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  // Suppress auto-start so that the test can await the complete render.
  vm.runInContext(script.replace('update();setInterval(update,5000);', ''), context);
  await vm.runInContext('update()', context);
  assert.equal(document.querySelector('#error').textContent, '', label);
  const expected = (payload.probes || []).reduce((n, p) => n + (p.rows || []).length, 0);
  assert.equal((document.querySelector('#probes').innerHTML.match(/<tr>/g) || []).length,
    expected, label + ': every probe row rendered');
  if (payload.runs?.length) assert.equal(plots, 7, label + ': charts rendered');
  console.log(`${label}: passed (${expected} timing rows, ${plots} charts)`);
}

(async () => {
  await check({}, 'empty startup');
  await check({probes: [{tag: 'legacy', identity: {claims: 69, precision: 'fixed12'},
    rows: [{update: 1, seconds: 33, gpu_allocated_gib: 20}]},
    {tag: 'pipeline', rows: [{update: 2, seconds: 26, gpu_gib: 19.5}]}]},
    'mixed timing formats');
  if (process.argv[2]) await check(JSON.parse(fs.readFileSync(process.argv[2], 'utf8')),
    'live API capture');
})().catch(error => {console.error(error); process.exitCode = 1;});
