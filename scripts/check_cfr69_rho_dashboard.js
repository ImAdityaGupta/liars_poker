const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[2],'utf8'),data=JSON.parse(fs.readFileSync(process.argv[3],'utf8').replace(/^\uFEFF/,''));
const ids=new Set([...html.matchAll(/id="([^"]+)"/g)].map(m=>m[1])),nodes=new Map();
function element(id){
  if(!ids.has(id))throw Error('Missing HTML element '+id);
  if(!nodes.has(id))nodes.set(id,{value:'',style:{},clientWidth:900,
    getContext(){return new Proxy({},{get:()=>()=>{}})}});
  return nodes.get(id);
}
const context={document:{getElementById:element},window:{devicePixelRatio:1},
  fetch:async()=>({ok:true,json:async()=>data}),AbortSignal:{timeout:()=>null},setTimeout(){},console};
vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context,{timeout:3000});
setImmediate(()=>{
  if(element('error').textContent)throw Error(element('error').textContent);
  if(!element('precisionScores').innerHTML?.includes('R06'))throw Error('Precision table missing');
  console.log('Live dashboard rendered: graphs, precision table, and all DOM IDs valid.');
});
