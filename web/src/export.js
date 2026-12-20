import {zipSync,strToU8} from 'fflate';
import {act,writeNPZ} from './policy.js';
import {RNG} from './physics.js';

const cppFloat=v=>{if(!Number.isFinite(v))throw Error('Non-finite policy coefficient');let s=Number(v).toPrecision(9);if(!/[.eE]/.test(s))s+='.';return s+'f'};
const cppArray=a=>Array.from(a,cppFloat).join(', ');
const obsOrder=['floor_left','floor_center','floor_right','ir_left','ir_front','ir_right','estimated_left_track_speed','estimated_right_track_speed','previous_left_command','previous_right_command'];

export function makeHeader(actor){
 const [ni,h1,h2]=actor.dims;
 const rows=['// Generated Zumo PPO deterministic actor. Motor output: [-1,1].',
 '// See README.txt for sensor normalization, control timing and safety.',
 '#pragma once','#include <stdint.h>','#include <math.h>','#ifdef __AVR__','#include <avr/pgmspace.h>','#define ZUMO_FLASH PROGMEM','#define ZUMO_READ(p) pgm_read_float(p)','#else','#define ZUMO_FLASH','#define ZUMO_READ(p) (*(p))','#endif','namespace zumo_rl {',`constexpr unsigned INPUTS = ${ni};`];
 for(let i=0;i<3;i++)for(const k of ['W'+i,'b'+i])rows.push(`static const float ${k}[${actor.p[k].length}] ZUMO_FLASH = {${cppArray(actor.p[k])}};`);
 rows.push(`inline void actor(const float obs[${ni}], float out[2]) {`,
 `  float h1[${h1}], h2[${h2}];`,
 `  for (unsigned j=0;j<${h1};++j) { float v=ZUMO_READ(&b0[j]); for(unsigned i=0;i<${ni};++i) v+=obs[i]*ZUMO_READ(&W0[i*${h1}+j]); h1[j]=tanhf(v); }`,
 `  for (unsigned j=0;j<${h2};++j) { float v=ZUMO_READ(&b1[j]); for(unsigned i=0;i<${h1};++i) v+=h1[i]*ZUMO_READ(&W1[i*${h2}+j]); h2[j]=tanhf(v); }`,
 `  for (unsigned j=0;j<2;++j) { float v=ZUMO_READ(&b2[j]); for(unsigned i=0;i<${h2};++i) v+=h2[i]*ZUMO_READ(&W2[i*2+j]); out[j]=tanhf(v); }`,
 '}','}','#undef ZUMO_FLASH','#undef ZUMO_READ',`inline void zumo_actor(const float obs[${ni}], float out[2]) { zumo_rl::actor(obs,out); }`,'');
 return rows.join('\n')
}
export function makeVectors(actor){
 const rng=new RNG(123),inputs=Array.from({length:8},()=>Array.from({length:actor.dims[0]},(_,i)=>Math.fround(i<6?rng.next():rng.next()*2-1)));
 return {dims:actor.dims,observation_order:obsOrder.slice(0,actor.dims[0]),inputs,outputs:inputs.map(x=>act(actor,x)),absolute_tolerance:.0001}
}
function sketch(v){
 return `// Inference-only self-test. Does NOT enable motors.
#include "zumo_actor.h"
void setup() {
  Serial.begin(115200);
  unsigned long start=millis();
  while(!Serial && millis()-start<3000) {}
  const float inputs[8][${v.dims[0]}] = {\n    ${v.inputs.map(x=>'{'+cppArray(x)+'}').join(',\n    ')}\n  };
  const float expected[8][2] = {\n    ${v.outputs.map(x=>'{'+cppArray(x)+'}').join(',\n    ')}\n  };
  bool ok=true;
  for(unsigned i=0;i<8;++i) {
    float out[2]; zumo_actor(inputs[i],out);
    for(unsigned j=0;j<2;++j) {
      if(!isfinite(out[j]) || fabsf(out[j]-expected[i][j])>0.0001f) ok=false;
    }
  }
  Serial.println(ok ? "ACTOR TEST PASS" : "ACTOR TEST FAIL");
}
void loop() {}
`
}
export function policyBundle(actor,result,target,weights){
 if(!result?.complete||result.trials<1)throw Error('Complete an independent test before exporting a tested policy.');
 const v=makeVectors(actor),h=makeHeader(actor),passed=result.winRate>=target;
 const details={format:'zumo-tested-policy-v1',dims:actor.dims,observation_order:v.observation_order,action_order:['left_motor','right_motor'],simulation_control_interval_seconds:result.controlDt,simulation_match_limit_seconds:result.matchSeconds,evaluation_target:target,target_met:passed,evaluation:result,reward_weights:weights,note:'Independent browser simulation only; not physical validation. The actor is the exact tested snapshot.'};
 const csv='policy,opponent,trials,wins,losses,draws,win_rate,contact_rate,seed,match_seconds,control_dt,target,target_met\n'+[result.label,result.opponent,result.trials,result.wins,result.losses,result.draws,result.winRate,result.contactRate,result.seed,result.matchSeconds,result.controlDt,target,passed].join(',')+'\n';
 const readme=`ZUMO POLICY EXPORT\n\nThis ZIP contains the exact actor from the last completed independent browser test, even if newer training has since occurred.\nMatch limit: ${result.matchSeconds} simulated seconds. Test: ${result.label}; opponent: ${result.opponent}; seed: ${result.seed}; W/L/D: ${result.wins}/${result.losses}/${result.draws}; target: ${(target*100).toFixed(1)}%; measured win rate: ${(result.winRate*100).toFixed(1)}%; ${passed?'TARGET MET':'TARGET NOT MET'}.\n\nREIMPORT TO BROWSER\n1. Unzip the archive.\n2. Open the Zumo RL Training Lab website and click Import policy.\n3. Choose tested_actor.npz. This restores actor weights only, with a fresh critic and optimizer.\n4. Choose reward coefficients, opponent and training settings. Press Train / continue.\nTo resume a full browser session instead, save and load zumo_checkpoint.json separately.\n\nEMBEDDED INFERENCE SELF-TEST\n1. Open ZumoActorSelfTest/ZumoActorSelfTest.ino in Arduino IDE. It contains a copy of zumo_actor.h.\n2. Select the correct Pololu Zumo 32U4 board and port after installing the Pololu board support.\n3. Verify/compile. With motors safely disabled, upload the inference-only sketch and open Serial Monitor at 115200 baud. Expect ACTOR TEST PASS. This sketch never commands motors.\n4. Use zumo_actor.h and the test vectors in your own calibrated controller. Do not connect raw sensor values directly.\nInput order: ${v.observation_order.join(', ')}. First six inputs normalized to [0,1]; additional inputs normalized to [-1,1]. Outputs: continuous left/right motor command in [-1,1]. The simulator policy interval is 100 ms.\n5. Calibrate IR, floor sensing, encoder-speed scaling, motor signs, timing and a separate boundary safety shield before driving. Use low-speed staged validation in a contained ring, with an accessible stop.\n\nThe Arduino sketch tests inference only; it is not a complete motor-control firmware. A simulation win rate does not establish physical performance. No real Zumo hardware has been tested.\n`;
 return zipSync({'tested_actor.npz':writeNPZ(actor),'zumo_actor.h':strToU8(h),'actor_test_vectors.json':strToU8(JSON.stringify(v,null,2)),'evaluation.json':strToU8(JSON.stringify(details,null,2)),'evaluation.csv':strToU8(csv),'README.txt':strToU8(readme),'ZumoActorSelfTest/ZumoActorSelfTest.ino':strToU8(sketch(v)),'ZumoActorSelfTest/zumo_actor.h':strToU8(h)})
}
