import assert from 'node:assert/strict';
import {randomNet,widenActor,act,forward,readNPZ,writeNPZ,toJSON,fromJSON,selectBackend,PPO,sample} from '../src/policy.js';
import {RNG} from './mock-physics.js';
const rng=new RNG(123456);
for(const ni of [6,10]){
 const small=randomNet([ni,16,16,2],rng,true),original=toJSON(small);
 for(const [h1,h2] of [[32,16],[16,32],[32,32],[32,64],[128,128]]){
  const larger=widenActor(small,h1,h2,rng);
  assert.deepEqual(larger.dims,[ni,h1,h2,2]);
  assert.deepEqual(Array.from(larger.logstd),Array.from(small.logstd));
  for(let i=0;i<200;i++){
   const obs=Array.from({length:ni},()=>rng.uniform(-1,1));
   assert.deepEqual(forward(larger,obs),forward(small,obs));
   assert.deepEqual(act(larger,obs),act(small,obs));
  }
  const restored=readNPZ(writeNPZ(larger));
  assert.deepEqual(toJSON(restored),toJSON(larger));
  assert.deepEqual(toJSON(fromJSON(toJSON(larger),true)),toJSON(larger));
  assert.deepEqual(toJSON(small),original);
 }
 assert.throws(()=>widenActor(small,8,32,rng));
 assert.throws(()=>widenActor(small,129,32,rng));
 assert.throws(()=>widenActor(small,16,16,rng));
}
const model=widenActor(randomNet([10,16,16,2],rng,true),32,64,rng);
const critic=randomNet([24,64,64,1],rng),backend=await selectBackend('cpu'),ppo=new PPO(model,critic,.00015);
const n=32,x=new Float32Array(n*10),g=new Float32Array(n*24),z=new Float32Array(n*2),lp=new Float32Array(n),adv=new Float32Array(n),ret=new Float32Array(n);
for(let i=0;i<n;i++){const obs=Array.from({length:10},()=>rng.uniform(-1,1)),s=sample(model,obs,rng);x.set(obs,10*i);g.set(Array.from({length:24},()=>rng.uniform(-1,1)),24*i);z.set(s.z,2*i);lp[i]=s.lp;adv[i]=rng.uniform(-1,1);ret[i]=rng.uniform(-1,1)}
const trained=await ppo.update({x,g,z,lp,adv,ret},2,16,rng);
assert(trained.actor.p.W2.slice(16*2).some(x=>x!==0),'New units must get nonzero outgoing weights after PPO');
assert(trained.actor.p.W0.some((x,i)=>i%32>=16&&x!==model.p.W0[i]),'Extra layer-1 units must be trainable');
assert.equal(backend,'cpu');ppo.dispose();
console.log('Widening tests passed: exact original deterministic outputs and means (2,000 observations), logstd, NPZ/JSON, invalid sizes, PPO learns new units.');
