// Execute the actual dashboard renderer against a captured live payload.
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync('visuals/showdown_meta_dashboard.html','utf8');
const data=JSON.parse(fs.readFileSync(process.argv[2],'utf8').replace(/^\uFEFF/,''));
const ids=new Set([...html.matchAll(/id="([^"]+)"/g)].map(x=>x[1]));
const nodes=new Map();let points=0;
function finite(...args){if(args.some(x=>typeof x==='number'&&!Number.isFinite(x)))throw Error('Nonfinite chart coordinate')}
function element(id){
  if(!ids.has(id))throw Error('Unknown element '+id);
  if(!nodes.has(id))nodes.set(id,{textContent:'',innerHTML:'',width:560,height:250,
    getContext(){return {clearRect:finite,beginPath(){},setLineDash(){},moveTo:finite,lineTo:finite,
      stroke(){},fillText:finite,arc(...a){finite(...a);points++},fill(){}}}});
  return nodes.get(id);
}
vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],{
  document:{getElementById:element},fetch:async()=>({ok:true,json:async()=>data}),setInterval(){},console
},{timeout:2000});
setImmediate(()=>{
  const expectedError=data.views.meta.status.error||'';
  if(element('error').textContent!==expectedError)throw Error('Unexpected render error: '+element('error').textContent);
  if(!element('comparisons').innerHTML.includes('Candidate 1'))throw Error('Completed candidate missing');
  if(!element('comparisons').innerHTML.includes('Pending'))throw Error('Pending stronger score not distinguished');
  if(!element('tasks').innerHTML.includes('Complete'))throw Error('Completed tasks missing');
  if(points<4)throw Error('Scores missing from graphs');
  console.log(JSON.stringify({stage:element('stage').textContent,progress:element('count').textContent,chartPoints:points,error:element('error').textContent}));
});
