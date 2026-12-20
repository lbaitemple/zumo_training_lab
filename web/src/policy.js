import {unzipSync,zipSync,strToU8} from 'fflate';
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgpu';
import {RNG,clip} from './physics.js';
const keys=['W0','b0','W1','b1','W2','b2'];
let nextId=0;
const size=s=>s.reduce((a,b)=>a*b,1);
const looks=(dims)=>[10,6].includes(dims[0])&&dims.length===4&&dims[3]===2&&dims.slice(1,3).every(n=>Number.isInteger(n)&&n>=1&&n<=128);
function npy(bytes){
 if(bytes.length<10||bytes[0]!==147||new TextDecoder().decode(bytes.slice(1,6))!=='NUMPY')throw Error('Invalid NPY entry');
 const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),ver=bytes[6],off=ver===1?10:12,len=ver===1?v.getUint16(8,true):v.getUint32(8,true);
 const head=new TextDecoder().decode(bytes.slice(off,off+len));
 if(!/['"]descr['"]\s*:\s*['"]<f4['"]/.test(head)||!/['"]fortran_order['"]\s*:\s*False/.test(head))throw Error('Expected little-endian float32, C-order arrays');
 const match=head.match(/['"]shape['"]\s*:\s*\(([^)]*)\)/);if(!match)throw Error('Missing array shape');
 const shape=match[1].split(',').map(v=>v.trim()).filter(Boolean).map(Number);
 const n=size(shape);if(!shape.length||shape.some(x=>!Number.isInteger(x)||x<1||x>128)||n>50000||off+len+n*4!==bytes.length)throw Error('Unsupported or invalid array shape');
 const data=new Float32Array(n);for(let i=0;i<n;i++)data[i]=v.getFloat32(off+len+4*i,true);
 if(data.some(x=>!Number.isFinite(x)))throw Error('Non-finite checkpoint parameter');return {shape,data}
}
function makeNpy(data,shape){
 const shapeStr=shape.length===1?shape[0]+',':shape.join(', ');
 let header="{'descr': '<f4', 'fortran_order': False, 'shape': ("+shapeStr+"), }";
 const padding=(16-((10+header.length+1)%16))%16;header+=' '.repeat(padding)+'\n';
 const h=strToU8(header),bytes=new Uint8Array(10+h.length+data.length*4);bytes.set([147,78,85,77,80,89,1,0]);
 const v=new DataView(bytes.buffer);v.setUint16(8,h.length,true);bytes.set(h,10);data.forEach((x,i)=>v.setFloat32(10+h.length+i*4,x,true));return bytes
}
export function readNPZ(buffer){
 if(buffer.byteLength>4e6)throw Error('Actor NPZ exceeds 4 MB');
 const entries=unzipSync(new Uint8Array(buffer),{filter:file=>file.originalSize<=200100});
 const p={};for(const k of [...keys,'logstd']){if(!entries[k+'.npy'])throw Error('Missing actor array '+k);p[k]=npy(entries[k+'.npy'])}
 const dims=[p.W0.shape[0],p.W0.shape[1],p.W1.shape[1],p.W2.shape[1]];if(!looks(dims))throw Error('Expected supported 6/10-input actor, two hidden layers, two outputs');
 for(let i=0;i<3;i++){if(p['W'+i].shape.join(',')!==[dims[i],dims[i+1]].join(',')||p['b'+i].shape.join(',')!==String(dims[i+1]))throw Error('Actor shape mismatch')}
 if(p.logstd.shape.join(',')!=='2')throw Error('Expected two log standard deviations');
 return {dims,p:Object.fromEntries(keys.map(k=>[k,p[k].data])),logstd:p.logstd.data}
}
export function writeNPZ(actor){
 const p={};for(let i=0;i<3;i++){p['W'+i+'.npy']=makeNpy(actor.p['W'+i],[actor.dims[i],actor.dims[i+1]]);p['b'+i+'.npy']=makeNpy(actor.p['b'+i],[actor.dims[i+1]])}
 p['logstd.npy']=makeNpy(actor.logstd,[2]);return zipSync(p);
}
export function randomNet(dims,rng,actor=false){
 const p={};for(let i=0;i<3;i++){const a=dims[i],b=dims[i+1],scale=(i===2&&actor)?0.035:Math.sqrt(2/(a+b));p['W'+i]=Float32Array.from({length:a*b},()=>rng.normal()*scale);p['b'+i]=new Float32Array(b)}
 return {dims,p,...(actor?{logstd:new Float32Array([-.6,-.6])}:{})}
}
// Function-preserving widening: old neurons retain their weights, while new
// features have random incoming weights and zero influence on old outputs.
export function widenActor(actor,h1,h2,rng){
 const [ni,a,b,no]=actor.dims;
 const dims=[ni,h1,h2,no];
 if(!looks(dims)||h1<a||h2<b)throw Error('Choose hidden widths at least as large as the current actor, up to 128.');
 if(h1===a&&h2===b)throw Error('Choose at least one larger hidden layer.');
 const out=randomNet(dims,rng,true);
 for(let i=0;i<ni;i++)for(let j=0;j<a;j++)out.p.W0[i*h1+j]=actor.p.W0[i*a+j];
 out.p.b0.set(actor.p.b0);
 // New layer-1 units must not influence existing layer-2 units yet.
 for(let i=0;i<h1;i++)for(let j=0;j<b;j++)out.p.W1[i*h2+j]=i<a?actor.p.W1[i*b+j]:0;
 out.p.b1.set(actor.p.b1);
 // New layer-2 outputs start at zero; gradients can activate these paths.
 out.p.W2.fill(0);out.p.W2.set(actor.p.W2);out.p.b2.set(actor.p.b2);
 out.logstd.set(actor.logstd);
 return out
}
export function clone(net){return {dims:[...net.dims],p:Object.fromEntries(keys.map(k=>[k,Float32Array.from(net.p[k])])),...(net.logstd?{logstd:Float32Array.from(net.logstd)}:{})}}
export function toJSON(net){return {dims:net.dims,p:Object.fromEntries(keys.map(k=>[k,Array.from(net.p[k])])),...(net.logstd?{logstd:Array.from(net.logstd)}:{})}}
export function fromJSON(obj,actor){
 const d=obj?.dims;if(!Array.isArray(d)||d.length!==4||d.some(x=>!Number.isInteger(x)||x<1||x>128)||(actor?!looks(d):d[3]!==1))throw Error('Invalid checkpoint network dimensions');
 const out={dims:d.slice(),p:{}};const valid=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);
 for(let i=0;i<3;i++){for(const [k,n] of [['W'+i,d[i]*d[i+1]],['b'+i,d[i+1]]]){if(!valid(obj.p?.[k],n))throw Error('Invalid parameter '+k);out.p[k]=Float32Array.from(obj.p[k])}}
 if(actor){if(!valid(obj.logstd,2))throw Error('Invalid logstd');out.logstd=Float32Array.from(obj.logstd)}
 return out
}
export function forward(net,x){
 let h=x;for(let i=0;i<3;i++){let b=net.dims[i+1],o=new Array(b),w=net.p['W'+i],bias=net.p['b'+i];for(let j=0;j<b;j++){let n=bias[j];for(let k=0;k<net.dims[i];k++)n+=h[k]*w[k*b+j];o[j]=i<2?Math.tanh(n):n}h=o}
 return h
}
export function act(actor,x){return forward(actor,x).map(Math.tanh)}
export function sample(actor,x,rng){
 const mu=forward(actor,x),logs=actor.logstd,z=mu.map((m,i)=>m+Math.exp(logs[i])*rng.normal()),lp=z.reduce((v,a,i)=>v-.5*((a-mu[i])**2*Math.exp(-2*logs[i])+2*logs[i]+Math.log(2*Math.PI)),0);
 return {z,lp,a:z.map(Math.tanh)}
}
export async function selectBackend(request){
 const candidates=request==='auto'?['webgpu','cpu']:[request];
 for(const backend of candidates){
  try{if(backend==='webgpu'&&!globalThis.navigator?.gpu)throw Error('WebGPU is not available in this browser worker');if(!await tf.setBackend(backend))throw Error('Backend unavailable');await tf.ready();
   const t=tf.tidy(()=>tf.matMul(tf.tensor2d([[1,2]]),tf.tensor2d([[3],[4]])));const v=(await t.data())[0];t.dispose();if(Math.abs(v-11)>1e-4)throw Error('Backend arithmetic verification failed');return tf.getBackend()
  }catch(e){if(request!=='auto'||backend==='cpu')throw Error(backend+' backend: '+e.message)}
 }
}
class Network {
 constructor(snapshot,actor){
  this.dims=snapshot.dims;const id=nextId++;this.vars={};
  for(let i=0;i<3;i++)for(const [key,shape] of [['W'+i,[this.dims[i],this.dims[i+1]]],['b'+i,[this.dims[i+1]]]])this.vars[key]=tf.tidy(()=>tf.variable(tf.tensor(snapshot.p[key],shape),true,'z'+id+key));
  if(actor)this.vars.logstd=tf.tidy(()=>tf.variable(tf.tensor1d(snapshot.logstd),true,'z'+id+'logstd'))
 }
 f(x){for(let i=0;i<3;i++){x=x.matMul(this.vars['W'+i]).add(this.vars['b'+i]);if(i<2)x=x.tanh()}return x}
 async snap(){
  const p={};for(const k of keys)p[k]=Float32Array.from(await this.vars[k].data());
  return {dims:this.dims.slice(),p,...(this.vars.logstd?{logstd:Float32Array.from(await this.vars.logstd.data())}:{})}
 }
 dispose(){Object.values(this.vars).forEach(v=>v.dispose())}
}
function updateOpt(opt,vars,loss){
 const {value,grads}=tf.variableGrads(loss,Object.values(vars));const gs=Object.values(grads);
 const norm=tf.addN(gs.map(g=>g.square().sum())).sqrt(),scale=tf.minimum(1,tf.scalar(.5).div(norm.add(1e-8)));
 const clipped=Object.fromEntries(Object.entries(grads).map(([k,g])=>[k,g.mul(scale)]));opt.applyGradients(clipped);
 return value
}
export class PPO {
 constructor(actor,critic,lr){this.a=new Network(actor,true);this.c=new Network(critic,false);this.ao=tf.train.adam(lr);this.co=tf.train.adam(lr*3);this.lr=lr}
 async update(batch,epochs,mb,rng){
  const n=batch.lp.length,idim=this.a.dims[0],cdim=this.c.dims[0];
  const tensors=[tf.tensor2d(batch.x,[n,idim]),tf.tensor2d(batch.g,[n,cdim]),tf.tensor2d(batch.z,[n,2]),tf.tensor1d(batch.lp),tf.tensor1d(batch.adv),tf.tensor1d(batch.ret)];let totalA=0,totalC=0,count=0;
  try{
   for(let e=0;e<epochs;e++){const order=Array.from({length:n},(_,i)=>i);for(let i=n-1;i>0;i--){const j=Math.floor(rng.next()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
    for(let off=0;off<n;off+=mb){
     const losses=tf.tidy(()=>{
      const idx=tf.tensor1d(order.slice(off,off+mb),'int32'),[x,g,z,old,adv,ret]=tensors.map(t=>tf.gather(t,idx));
      const l1=updateOpt(this.ao,this.a.vars,()=>{
       const ls=this.a.vars.logstd,mu=this.a.f(x),lp=z.sub(mu).square().mul(ls.mul(-2).exp()).add(ls.mul(2)).add(Math.log(2*Math.PI)).sum(1).mul(-.5);
       const ratio=lp.sub(old).clipByValue(-20,20).exp(),obj=tf.minimum(ratio.mul(adv),ratio.clipByValue(.8,1.2).mul(adv)).mean();
       return obj.neg().sub(ls.sum().mul(.005));
      });
      this.a.vars.logstd.assign(this.a.vars.logstd.clipByValue(-2.3,.3));
      const l2=updateOpt(this.co,this.c.vars,()=>this.c.f(g).reshape([-1]).sub(ret).square().mean().mul(.5));
      return tf.stack([l1,l2]);
     });const v=await losses.data();losses.dispose();if(v.some(x=>!Number.isFinite(x)))throw Error('Non-finite PPO optimization loss');totalA+=v[0];totalC+=v[1];count++;
    }
    await new Promise(r=>setTimeout(r,0));
   }
   const actor=await this.a.snap(),critic=await this.c.snap();
   for(const net of [actor,critic])for(const p of Object.values(net.p))if(p.some(v=>!Number.isFinite(v)))throw Error('Non-finite weights; previous policy retained');
   return {actor,critic,actorLoss:totalA/count,criticLoss:totalC/count}
  }finally{tensors.forEach(t=>t.dispose())}
 }
 dispose(){this.a.dispose();this.c.dispose();this.ao.dispose();this.co.dispose()}
}
