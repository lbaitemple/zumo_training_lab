import {build} from 'esbuild';
import fs from 'node:fs/promises';
import path from 'node:path';
const out='.widen-test.mjs';
try{
 await build({entryPoints:['test/widen-case.js'],bundle:true,platform:'node',target:'node22',format:'esm',packages:'external',outfile:out,plugins:[{name:'mock-physics-import',setup(b){b.onResolve({filter:/^\.\/physics\.js$/},()=>({path:path.resolve('test/mock-physics.js')}))}}]});
 await import('../'+out);
}finally{await fs.rm(out,{force:true})}
