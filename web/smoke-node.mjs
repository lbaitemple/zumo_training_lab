import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
const temp=await fs.mkdtemp(path.join(os.tmpdir(),'zumo-browser-test-'));
import {build} from 'esbuild';
await build({entryPoints:['src/worker.js'],bundle:true,platform:'node',target:'node22',format:'esm',packages:'external',outfile:'.smoke-worker.mjs',plugins:[{name:'assets',setup(b){
 b.onResolve({filter:/\?(raw|url)$/},args=>({path:args.path,namespace:'asset'}));
 b.onLoad({filter:/.*/,namespace:'asset'},async args=>{
 const file=args.path.split('?')[0],resolved=file==='@mujoco/mujoco/mujoco.wasm'?path.resolve('node_modules/@mujoco/mujoco/mujoco.wasm'):path.resolve('src',file);
 const value=args.path.endsWith('?raw')?await fs.readFile(resolved,'utf8'):resolved;return {contents:'export default '+JSON.stringify(value),loader:'js'}
 });
}}]});
const nativeFetch=globalThis.fetch;
globalThis.fetch=async url=>typeof url==='string'&&url.startsWith('/')?new Response(await fs.readFile(url)):nativeFetch(url);
globalThis.onmessage=null;
let messages=[],waiters=[],pauseValidation=false;
globalThis.postMessage=m=>{messages.push(m);if(pauseValidation&&m.type==='validationProgress'&&m.done===2){pauseValidation=false;globalThis.onmessage({data:{type:'pause'}})}if(!['frame','traceStart','traceSteps','stats'].includes(m.type))console.log(m.type,JSON.stringify(m).slice(0,400));if(m.type==='stats')console.log('stats',m.steps,m.bestRate,m.actorLoss);for(let i=waiters.length-1;i>=0;i--)if(waiters[i].f(m)){waiters[i].r(m);waiters.splice(i,1)}};
const waitFor=f=>new Promise(r=>{let m=messages.find(f);if(m)r(m);else waiters.push({f,r})});
const waitIdle=async m=>{messages=[];await globalThis.onmessage({data:m});if(messages.some(x=>x.type==='error'))throw Error(messages.find(x=>x.type==='error').text);return messages};
await import('./.smoke-worker.mjs');await waitFor(x=>x.type==='ready');
const weights=JSON.parse(await fs.readFile('src/rewards.json')).default,config={weights,opponent:'idle',target:.9,budget:64,envs:2,rollout:32,epochs:1,lr:.00015,validationTrials:500,validationEvery:32,backend:'cpu',policy:'latest',trials:4,seed:490000};
await waitIdle({type:'step',config});pauseValidation=true;let res=await waitIdle({type:'validate',config});const validation=res.find(x=>x.type==='validationEnd')?.result;if(!validation||validation.requested!==500||validation.complete||validation.trials!==2)throw Error('Partial validation did not pause correctly');
res=await waitIdle({type:'test',config:{...config,opponent:'random'}});if(!res.some(x=>x.type==='testResult'&&x.result.trials===4))throw Error('Test did not complete');
const before=res.find(x=>x.type==='testResult').result;
res=await waitIdle({type:'resize',h1:48,h2:64});if(!res.some(x=>x.type==='stats'&&x.dims.join(',')==='10,48,64,2'))throw Error('Actor resize failed');
res=await waitIdle({type:'test',config:{...config,opponent:'random'}});
const after=res.find(x=>x.type==='testResult').result;
for(const k of ['wins','losses','draws','meanReturn','contactRate'])if(before[k]!==after[k])throw Error('Unexpected match behavior change on widening: '+k);
console.log('Real MuJoCo widening smoke: identical four-match outcomes, contacts and returns.');
res=await waitIdle({type:'download',kind:'latest'});await fs.writeFile(path.join(temp,'zumo_browser_actor.npz'),res.find(x=>x.type==='download').data);
res=await waitIdle({type:'download',kind:'json'});const data=res.find(x=>x.type==='download').data;await fs.writeFile(path.join(temp,'zumo_browser_checkpoint.json'),data);
await waitIdle({type:'load',name:'checkpoint.json',data:new TextEncoder().encode(data)});
// Compact actors must also work with genuine MuJoCo observations, not just mocked rollouts.
for(const [h1,h2] of [[4,4],[8,8],[16,16],[16,32]]){
 const expected=[10,h1,h2,2].join(',');
 res=await waitIdle({type:'resize',h1,h2,fresh:true,config});
 if(!res.some(x=>x.type==='stats'&&x.dims.join(',')===expected&&x.steps===0&&x.updates===0))throw Error('Compact actor not initialized: '+expected);
 await waitIdle({type:'step',config});
 res=await waitIdle({type:'download',kind:'latest'});
 const bytes=res.find(x=>x.type==='download').data;
 res=await waitIdle({type:'load',name:'compact.npz',data:bytes});
 if(!res.some(x=>x.type==='stats'&&x.dims.join(',')===expected))throw Error('Compact NPZ reload failed: '+expected);
}
console.log('Real MuJoCo compact smoke: all four sizes initialized, stepped and reloaded from NPZ.');
console.log('SMOKE PASSED. Checkpoints:',temp);
await fs.unlink('.smoke-worker.mjs');
