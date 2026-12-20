// Integration-test double. Not included in the production simulator.
export {CONTROL_DT,MATCH_SECONDS,HORIZON} from '../src/match.js';
export const clip=(x,l,h)=>Math.max(l,Math.min(h,x));
export class RNG{
 constructor(seed){this.state=seed>>>0}
 next(){this.state=(1664525*this.state+1013904223)>>>0;return this.state/4294967296}
 uniform(a,b){return a+(b-a)*this.next()}
 normal(){return Math.sqrt(-2*Math.log(Math.max(1e-12,this.next())))*Math.cos(2*Math.PI*this.next())}
}
export async function initPhysics(){return {}}
export function opponent(){return [0,0]}
export class Arena{
 constructor(core,seed){this.rng=new RNG(seed);this.reset()}
 reset(easy=false,seed=null){this.done=false;this.t=0;this.seed=seed;return this.obs=Array.from({length:2},()=>Array(10).fill(.2))}
 poses(){return [[0,0,0],[.2,0,3.14]]}
 global(i,obs,d){return Array(14+d).fill(.2)}
 step(applied,w){
  const k=this.seed===null?-1:this.seed-1000000000,n=k<0?0:k%500,round=k<0?-1:Math.floor(k/500);
  // 450 pass, 449 fail; next block fails; then 450, 451, 460 pass.
  const counts=[450,449,449,450,451,460],wins=counts[round]??500,side=n%2;
  this.done=true;this.t=1;
  return {t:1,done:true,p:this.poses(),obs:this.obs,applied,rewards:[1,-1],terms:[{},{}],contact:true,winner:n<wins?side:1-side}
 }
 dispose(){}
}
