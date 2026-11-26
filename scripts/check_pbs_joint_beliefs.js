// Execute the explainer's actual math without a DOM.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('docs/explainers/pbs_joint_beliefs.html','utf8');
const code=html.match(/<script>([\s\S]*)<\/script>/)[1];
const context={};vm.createContext(context);vm.runInContext(code,context);
const {jointBelief,realDeal}=context.pbsBeliefMath;
const close=(a,b)=>assert(Math.abs(a-b)<1e-10,`${a} != ${b}`);
const D=[[1/6,1/3],[1/3,1/6]];
const initial=jointBelief(D,[.5,.5],[.5,.5]);close(initial.m1[0],.5);close(initial.J[0][0],1/6);
const reveal=jointBelief(D,[.5,.5],[1,0]);close(reveal.m1[0],1/3);close(reveal.m1[1],2/3);close(reveal.m2[0],1);
assert.strictEqual(jointBelief([[0,.5],[.5,0]],[1,0],[1,0]).J,null);
const real=realDeal();assert.strictEqual(real.hands.length,246);close(real.D.flat().reduce((a,b)=>a+b,0),1);
let zero=0;real.D.forEach((r,i)=>r.forEach((v,j)=>{close(v,real.D[j][i]);if(v===0)zero++;if(real.hands[i].some((n,k)=>n+real.hands[j][k]>4))assert.strictEqual(v,0);}));
const x=real.hands.map(h=>Math.exp(h[5])),y=real.hands.map(h=>Math.exp(-h[5]/2));
const full=jointBelief(real.D,x,y);close(full.m1.reduce((a,b)=>a+b,0),1);close(full.m2.reduce((a,b)=>a+b,0),1);
// The shortcut used by the solver equals summing the explicit joint.
full.m1.forEach((v,i)=>close(v,x[i]*real.D[i].reduce((s,d,j)=>s+d*y[j],0)/full.z));
console.log(JSON.stringify({passed:true,hands:246,joint_cells:246*246,impossible_cells:zero,toy_reveal_p1_ace:reveal.m1[0]}));
