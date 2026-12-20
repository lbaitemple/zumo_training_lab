import {MATCH_SECONDS} from './match.js';
export const VALIDATION_TRIALS=500;
export const REQUIRED_ROUNDS=3;
// Reserve a disjoint evaluation namespace. Each round consumes a different 500-match block.
export const VALIDATION_SEED_START=1000000000;
export const VALIDATION_SEED_END=1900000000;
export const requiredWins=target=>Math.ceil(target*VALIDATION_TRIALS-1e-9);
export const validationKey=cfg=>JSON.stringify(['qualification-v4',MATCH_SECONDS,cfg.weights,cfg.opponent,VALIDATION_TRIALS,REQUIRED_ROUNDS,cfg.target]);
export function roundSeed(serial){
 const seed=VALIDATION_SEED_START+serial*VALIDATION_TRIALS;
 if(!Number.isSafeInteger(serial)||serial<0||seed+VALIDATION_TRIALS>VALIDATION_SEED_END)throw Error('Validation seed space exhausted');
 return seed
}
export function independentSeedAllowed(seed,trials){return seed+trials<=VALIDATION_SEED_START||seed>=VALIDATION_SEED_END}
export function advanceQualification(passes,row,target){
 if(!row.complete||row.trials!==VALIDATION_TRIALS||row.wins+row.losses+row.draws!==VALIDATION_TRIALS)return passes;
 if(row.wins<requiredWins(target))return [];
 if(passes.some(p=>p.seed===row.seed))throw Error('Cannot count the same validation seed block twice');
 return [...passes,row].slice(0,REQUIRED_ROUNDS)
}
