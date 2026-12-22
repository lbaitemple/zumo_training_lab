import profiles from './rewards.json';
import {CONTROL_DT,MATCH_SECONDS,clock} from './match.js';
import {setupRewardChart,traceMessage,clearRewardTraces,TERM_LABELS} from './reward-chart.js';
import {renderWinDashboard,completedHistory} from './win-chart.js';
import {VALIDATION_TRIALS,REQUIRED_ROUNDS,validationKey} from './validation.js';
const $=id=>document.getElementById(id), val=id=>$(id).value, num=id=>Number(val(id)), pct=x=>(x*100).toFixed(1)+'%', fmt=x=>Number(x).toFixed(3), set=(id,str)=>$(id).textContent=str;
let ready=false,busy='loading',bestRate=-1,stats={},lastTest=null,hasTested=false,frame=null,validationProgress=null,testProgress=null,lastTestSummary=null;
const worker=new Worker(new URL('./worker.js',import.meta.url),{type:'module'});
const labels={win_bonus:'Win bonus',loss_penalty:'Loss penalty',draw_penalty:'Draw penalty',time_penalty:'Time penalty / step',heading:'Heading alignment',approach:'Approach opponent',push:'Push progress',contact_bonus:'Contact bonus',boundary_progress:'Boundary progress',edge_penalty:'Edge penalty',turn_penalty:'Turning penalty',stall_penalty:'Stalemate penalty'};
const tips={win_bonus:'Terminal push-out reward',loss_penalty:'Penalty when learner exits ring',draw_penalty:'Penalty for timeout / double exit',time_penalty:'Negative reward each step',heading:'Improve facing toward opponent',approach:'Reduce distance to opponent',push:'Reward outward opponent displacement during contact',contact_bonus:'Bonus for forward-facing pushing',boundary_progress:'Discourage movement toward own edge',edge_penalty:'Penalty near own edge',turn_penalty:'Discourage excessive turning',stall_penalty:'Penalize pushing with little progress'};
for(const [key,label] of Object.entries(labels)){const row=document.createElement('div');row.className='reward-row';const l=document.createElement('label');l.htmlFor='r_'+key;l.textContent=label;l.title=tips[key];const input=document.createElement('input');input.id='r_'+key;input.type='number';input.min='0';input.max=['win_bonus','loss_penalty','draw_penalty'].includes(key)?'1000':'100';input.step='any';input.value=profiles.default[key];input.addEventListener('input',()=>{document.querySelectorAll('.preset').forEach(x=>x.classList.remove('selected'));nativeCommands();drawChart()});row.append(l,input);$('rewards').append(row)}
const weights=()=>Object.fromEntries(Object.keys(labels).map(k=>[k,num('r_'+k)]));
function rewards(w,preset=null){for(const k in labels)$('r_'+k).value=w[k];$('defaultPreset').classList.toggle('selected',preset==='default');$('finishPreset').classList.toggle('selected',preset==='finishing');nativeCommands();drawChart()}
$('defaultPreset').onclick=$('resetRewards').onclick=()=>rewards(profiles.default,'default');$('finishPreset').onclick=()=>rewards(profiles.finishing,'finishing');
const config=()=>({weights:weights(),opponent:val('opponent'),target:num('target')/100,backend:val('backend'),budget:num('budget'),envs:num('envs'),rollout:num('rollout'),epochs:num('epochs'),lr:num('lr'),validationTrials:VALIDATION_TRIALS,validationEvery:num('validationEvery'),policy:val('testPolicy'),trials:num('trials'),seed:num('testSeed')});
function notice(s,error=false){set('notice',s);$('notice').classList.toggle('error',error)}
const available=['freshActor','resizeActor','play','step','reset','train','test','saveLatest','saveJSON','loadFile','restart','jumpImport','jumpTrain','jumpTest','jumpExport','guideImport','dashboardTrain','dashboardPlay','dashboardTest','validateNow'];
let currentDims=[10,32,32,2];
function archStatus(){
 const [ni,a,b,no]=currentDims,h1=num('actorH1'),h2=num('actorH2'),valid=Number.isInteger(h1)&&Number.isInteger(h2)&&h1>=1&&h2>=1&&h1<=128&&h2<=128,changed=h1!==a||h2!==b;
 const n=ni*h1+h1+h1*h2+h2+h2*no+no,canWiden=h1>=a&&h2>=b&&changed;
 set('actorCurrent',currentDims.join(' → '));
 set('actorProposed',valid?n.toLocaleString()+' parameters · '+(n*4/1024).toFixed(2)+' KiB':'Enter integer widths 1–128');
 const key=h1+','+h2;
 $('actorPreset').value=Array.from($('actorPreset').options).some(o=>o.value===key)?key:'custom';
 $('freshActor').disabled=!(ready&&busy==='idle'&&valid);
 $('resizeActor').disabled=!(ready&&busy==='idle'&&valid&&canWiden);
}
function syncArchitecture(d){if(d.join(',')!==currentDims.join(',')){currentDims=d.slice();$('actorH1').value=d[1];$('actorH2').value=d[2]}archStatus()}
for(const id of ['actorH1','actorH2'])$(id).oninput=archStatus;
$('actorPreset').onchange=()=>{if(val('actorPreset')==='custom'){$('actorH1').focus();return}const [h1,h2]=val('actorPreset').split(',');$('actorH1').value=h1;$('actorH2').value=h2;archStatus()};
$('jumpActor').onclick=()=>$('actorSettings').scrollIntoView({block:'start',behavior:'smooth'});
$('resizeActor').onclick=()=>{const h1=num('actorH1'),h2=num('actorH2');if(confirm('Widen actor to '+h1+' × '+h2+'? Initial motor commands and critic are preserved. Adam and qualification reset. Save the old checkpoint first if needed.'))send('resize',{h1,h2},true)};
$('freshActor').onclick=()=>{const h1=num('actorH1'),h2=num('actorH2');if(confirm('Start a NEW '+h1+' × '+h2+' actor from random weights? Actor, critic, Adam, training counters and validation/test results will reset. Save your current checkpoint first if needed.'))send('resize',{h1,h2,fresh:true,config:config()},true)};
function enable(){const idle=ready&&busy==='idle';available.forEach(id=>$(id).disabled=!idle);$('saveBest').disabled=!idle||bestRate<0;$('saveTested').disabled=!idle||!hasTested;$('pause').disabled=$('dashboardPause').disabled=!['train','test','play','validate'].includes(busy);$('saveCSV').disabled=!lastTest;document.querySelectorAll('#browser input:not([type=file]):not(#traceSlider),#browser select:not(#traceView):not(#traceSeries):not(#traceRange),#resetRewards,#defaultPreset,#finishPreset').forEach(el=>el.disabled=!idle);archStatus()}
function send(type,extra={},action=false){if(type==='load'||type==='restart'){clearRewardTraces();validationProgress=null;testProgress=null}if(action){busy=type;enable()}worker.postMessage({type,...extra})}
$('play').onclick=()=>send('play',{config:config(),speed:num('speed')},true);$('step').onclick=()=>send('step',{config:config()},true);$('reset').onclick=()=>send('reset',{},true);
$('train').onclick=()=>{$('dashboard').scrollIntoView({block:'start',behavior:'smooth'});notice('Training…');$('progressBar').style.width='0%';set('progressLabel','Preparing validation and rollout');send('train',{config:config()},true)};
$('pause').onclick=()=>{send('pause');set('status','Pausing safely…');$('pause').disabled=$('dashboardPause').disabled=true};
$('test').onclick=()=>{$('dashboard').scrollIntoView({block:'start',behavior:'smooth'});send('test',{config:config()},true);set('testProgress','Starting…')};
$('dashboardTrain').onclick=()=>$('train').click();
$('dashboardPause').onclick=()=>$('pause').click();
$('dashboardPlay').onclick=()=>$('play').click();
$('dashboardTest').onclick=()=>$('test').click();
$('validateNow').onclick=()=>{notice('Validating current actor…');send('validate',{config:config()},true)};
$('liveRewardDetails').onclick=()=>{$('rewardMonitor').scrollIntoView({block:'start',behavior:'smooth'})};
$('backDashboard').onclick=()=>{$('dashboard').scrollIntoView({block:'start',behavior:'smooth'})};
$('saveTested').onclick=()=>send('download',{kind:'tested'});
$('saveLatest').onclick=()=>send('download',{kind:'latest'});$('saveBest').onclick=()=>send('download',{kind:'best',config:config()});$('saveJSON').onclick=()=>send('download',{kind:'json',config:config()});
$('restart').onclick=()=>{if(confirm('Reset actor, critic, training counters and validation history to the bundled seed?'))send('restart',{},true)};
$('loadFile').onchange=async()=>{const f=$('loadFile').files[0];if(!f)return;try{if(f.size>5000000)throw Error('Checkpoint exceeds 5 MB');if(!/\.(npz|json)$/i.test(f.name))throw Error('Choose a Zumo .npz or browser .json checkpoint');send('load',{name:f.name,data:await f.arrayBuffer()},true)}catch(e){notice(e.message,true)}$('loadFile').value=''};
$('target').oninput=()=>{set('targetPill','Target '+val('target')+'%');drawChart()};
for(const id of ['opponent','validationTrials','trials'])$(id).addEventListener('input',drawChart);
function download(name,data,mime){const u=URL.createObjectURL(new Blob([data],{type:mime})),a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),3000)}
$('saveCSV').onclick=()=>{if(!lastTest)return;const r=lastTest;download('browser_test.csv','policy,opponent,trials,wins,losses,draws,win_rate,contact_rate,seed,match_seconds,control_dt,complete\n'+[r.label,r.opponent,r.trials,r.wins,r.losses,r.draws,r.winRate,r.contactRate,r.seed,r.matchSeconds,r.controlDt,r.complete].join(',')+'\n','text/csv')};
$('winCSV').onclick=()=>{const cfg=config(),hist=completedHistory(stats,cfg);if(!hist.length)return;const csv=['validation_serial,qualification_round,consecutive_passes,seed,transitions,opponent,trials,wins,losses,draws,win_rate,best_win_rate,target,match_seconds',...hist.map(r=>[r.serial,r.round,r.streak,r.seed,r.steps,r.opponent||cfg.opponent,r.trials??cfg.validationTrials,r.wins??'',r.losses??'',r.draws??'',r.rate,r.best,cfg.target,MATCH_SECONDS].join(','))].join('\n');download('zumo_validation_curve.csv',csv+'\n','text/csv')};
worker.onerror=e=>{notice('Training worker: '+e.message,true);set('status','Worker unavailable');busy='failed';enable()};
worker.onmessage=({data:m})=>{
 switch(m.type){
 case 'ready':ready=true;busy='idle';enable();break;
 case 'status':set('status',m.text);busy=m.busy;if(busy==='idle'){if(validationProgress?.active)validationProgress={...validationProgress,active:false,partial:true};if(testProgress?.active)testProgress={...testProgress,active:false}}drawChart();enable();break;
 case 'notice':notice(m.text);break;
 case 'error':notice(m.text,true);set('testProgress','');break;
 case 'traceStart':case 'traceSteps':traceMessage(m);break;
 case 'frame':frame=m;drawArena();drawDetail(m);break;
 case 'stats':stats={...stats,...m};bestRate=m.bestRate;set('dims',m.dims.join(' → '));syncArchitecture(m.dims);set('backendBadge',m.backend.toUpperCase());set('steps',m.steps.toLocaleString());set('updates',m.updates);set('best',m.bestRate>=0?pct(m.bestRate):'—');set('validation',m.validation?.complete?pct(m.validation.winRate):'—');set('recent','Training W/L/D: '+m.recent.wins+' / '+m.recent.losses+' / '+m.recent.draws+' (last 100)');if(m.speed)set('speedStat',Math.round(m.speed)+' steps/s');if(Number.isFinite(m.actorLoss))set('lossStat','Actor loss '+fmt(m.actorLoss));if(m.budget){$('progressBar').style.width=100*m.runSteps/m.budget+'%';set('progressLabel','Block '+(m.block||1)+' · '+m.runSteps.toLocaleString()+' / '+m.budget.toLocaleString()+' transitions')}drawChart();enable();break;
 case 'validationProgress':validationProgress={...m,active:true};drawChart();break;
 case 'validationEnd':validationProgress={...m.result,active:false,partial:!m.result.complete};drawChart();break;
 case 'testProgress':testProgress={...m,active:true};set('testProgress',m.done+' / '+m.trials);drawChart();break;
 case 'testResult':{const r=lastTest=m.result;testProgress={active:false};lastTestSummary={result:r,target:m.target};hasTested=m.hasTested;if(r.complete)set('testedInfo','Last tested: '+pct(r.winRate)+' · '+r.opponent+' · seed '+r.seed);set('testRate',r.trials?pct(r.winRate):'—');set('testWLD',[r.wins,r.losses,r.draws].join(' / '));set('testContact',r.trials?pct(r.contactRate):'—');const outcome=!r.complete?'PARTIAL TEST':r.winRate>=m.target?'TARGET MET':'TARGET NOT MET';set('testDetail',outcome+' · '+r.label+' · '+r.opponent+' · seed '+r.seed+' · 95% Wilson CI '+pct(r.ci[0])+'–'+pct(r.ci[1]));set('testProgress',r.trials+' / '+r.requested);drawChart();enable();break}
 case 'download':download(m.name,m.data,m.mime);break;
 case 'resized':{validationProgress=null;testProgress=null;lastTest=null;lastTestSummary=null;hasTested=false;clearRewardTraces();set('testRate','—');set('testWLD','—');set('testContact','—');set('testProgress','');set('testDetail','Actor resized: run a fresh independent test.');set('testedInfo','Complete an independent test first.');if(m.fresh){$('progressBar').style.width='0%';set('progressLabel','No training run yet');set('lossStat','Actor loss —');set('speedStat','— steps/s')}set('loadedPolicy',(m.fresh?'New actor: ':'Widened actor: ')+m.after);break}
 case 'loaded':lastTest=null;lastTestSummary=null;testProgress=null;hasTested=false;set('testRate','—');set('testWLD','—');set('testContact','—');set('testProgress','');set('testDetail','Run a fresh independent test.');set('testedInfo','Complete an independent test first.');$('progressBar').style.width='0%';set('progressLabel','No active training run');set('lossStat','Actor loss —');set('speedStat','— steps/s');set('loadedPolicy','Loaded: '+m.name);drawChart();enable();break;
 case 'config':rewards(m.weights);$('opponent').value=m.opponent;$('target').value=m.target*100;$('target').oninput();if(m.ui){for(const id of ['backend','budget','envs','rollout','epochs','lr','validationEvery','trials'])if(m.ui[id]!==undefined)$(id).value=m.ui[id];if(m.ui.seed!==undefined)$('testSeed').value=m.ui.seed;if(m.ui.policy!==undefined)$('testPolicy').value=m.ui.policy;}drawChart();break;
 }
};
function openTab(name){for(const x of document.querySelectorAll('.tab'))x.classList.toggle('active',x.dataset.tab===name);for(const p of ['browser','guide','mac'])$(p).hidden=p!==name;if(name==='mac')nativeCommands();window.scrollTo({top:0,behavior:'auto'})}
for(const btn of document.querySelectorAll('.tab'))btn.onclick=()=>openTab(btn.dataset.tab);
$('headerGuide').onclick=$('checkpointHelp').onclick=()=>openTab('guide');
$('backToBrowser').onclick=()=>openTab('browser');
$('jumpImport').onclick=$('guideImport').onclick=()=>{openTab('browser');$('checkpointPanel').scrollIntoView({block:'center'});$('loadFile').click()};
$('jumpTrain').onclick=()=>{$('train').scrollIntoView({block:'center'});$('train').focus()};
$('jumpTest').onclick=()=>{$('evaluationPanel').scrollIntoView({block:'center'});$('test').focus()};
$('jumpReward').onclick=()=>{$('rewardMonitor').scrollIntoView({block:'start',behavior:'smooth'})};
$('jumpExport').onclick=()=>{$('checkpointPanel').scrollIntoView({block:'center'});$('saveJSON').focus()};
const c=$('arena'),ctx=c.getContext('2d'),W=c.width,H=c.height,scale=475,cx=W/2,cy=H/2;
function circle(x,y,r,fill,stroke,line=1){ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);if(fill){ctx.fillStyle=fill;ctx.fill()}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=line;ctx.stroke()}}
function drawArena(){ctx.clearRect(0,0,W,H);ctx.fillStyle='#0d151c';ctx.fillRect(0,0,W,H);circle(cx,cy,.5*scale+7,'#0a1016','#52636e',1.5);circle(cx,cy,.5*scale,'#d5e1e4');circle(cx,cy,.445*scale,'#202f38');ctx.save();ctx.beginPath();ctx.arc(cx,cy,.445*scale,0,2*Math.PI);ctx.clip();ctx.strokeStyle='#293f4a';ctx.lineWidth=1;for(let i=-250;i<=250;i+=28){ctx.beginPath();ctx.moveTo(cx+i,cy-250);ctx.lineTo(cx+i,cy+250);ctx.stroke();ctx.beginPath();ctx.moveTo(cx-250,cy+i);ctx.lineTo(cx+250,cy+i);ctx.stroke()}ctx.restore();circle(cx,cy,.3*scale,null,'#4a626a',1);ctx.strokeStyle='#627780';ctx.beginPath();ctx.moveTo(cx-8,cy);ctx.lineTo(cx+8,cy);ctx.moveTo(cx,cy-8);ctx.lineTo(cx,cy+8);ctx.stroke();
 if(!frame)return;
 for(let i=0;i<2;i++){const p=frame.p[i],learner=i===frame.side,col=learner?'#5dd0f0':'#ffad72';ctx.save();ctx.translate(cx+p[0]*scale,cy-p[1]*scale);ctx.rotate(-p[2]);if(learner){const o=frame.obs||[];for(const [j,a] of [[3,-65],[4,0],[5,65]]){ctx.save();ctx.rotate(a*Math.PI/180);ctx.strokeStyle='rgba(93,208,240,'+(0.14+(o[j]||0)*.60)+')';ctx.lineWidth=1.3;ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(24,0);ctx.lineTo(24+(.30*(1-(o[j]||0)))*scale,0);ctx.stroke();ctx.restore()}}
 ctx.fillStyle='#11171d';ctx.fillRect(-22,-25,43,10);ctx.fillRect(-22,15,43,10);ctx.strokeStyle=col;ctx.lineWidth=2;ctx.fillStyle=learner?'#254e60':'#624638';ctx.beginPath();ctx.roundRect(-22,-15,44,30,5);ctx.fill();ctx.stroke();ctx.fillStyle=col;ctx.fillRect(21,-22,5,44);ctx.beginPath();ctx.moveTo(13,0);ctx.lineTo(-5,-7);ctx.lineTo(-5,7);ctx.closePath();ctx.fill();for(const y of [-12,0,12]){ctx.fillStyle='#e5eef1';ctx.beginPath();ctx.arc(20,y,2,0,Math.PI*2);ctx.fill()}ctx.restore();ctx.fillStyle=col;ctx.font='bold 12px system-ui';ctx.textAlign='center';ctx.fillText(learner?'A':'B',cx+p[0]*scale,cy-p[1]*scale-32)}
}
const motorLabels=['Left','Right'],sensorLabels=['Floor L','Floor C','Floor R','IR L','IR C','IR R'],termNames=TERM_LABELS;
function bars(id,names,values,signed=false){const root=$(id);root.replaceChildren();names.forEach((n,i)=>{const v=Number(values[i]||0),row=document.createElement('div');row.className='barrow';const lab=document.createElement('span');lab.textContent=n;const b=document.createElement('div');b.className='bar';const f=document.createElement('div');f.className=signed?'motfill':'fill';if(signed){f.style.left=(v<0?50+v*50:50)+'%';f.style.width=Math.min(50,Math.abs(v)*50)+'%'}else f.style.width=Math.max(0,Math.min(100,v*100))+'%';b.append(f);const t=document.createElement('span');t.textContent=v.toFixed(2);row.append(lab,b,t);root.append(row)})}
function drawDetail(m){set('timer',clock(m.t*CONTROL_DT)+' / '+clock(MATCH_SECONDS));set('return',m.total.toFixed(2));set('reward',m.reward.toFixed(2));set('matchStatus',m.done?m.result.toUpperCase():m.contact?'Contact made':'In arena');bars('motors',motorLabels,m.applied[m.side],true);bars('sensors',sensorLabels,m.obs);$('terms').replaceChildren();for(const [key,name] of Object.entries(termNames)){const v=Number(m.terms[key]||0);const row=document.createElement('div');row.className='term';const a=document.createElement('span');a.textContent=name;const b=document.createElement('span');b.className=v>0?'positive':v<0?'negative':'';b.textContent=(v>0?'+':'')+fmt(v);row.append(a,b);$('terms').append(row)}}
function drawChart(){renderWinDashboard(stats,config(),validationProgress,lastTestSummary,testProgress);set('validation',$('dashLatest').textContent);set('best',$('dashBest').textContent);const qualified=stats.bestKey===validationKey(config())&&stats.qualification?.length===REQUIRED_ROUNDS;$('saveBest').textContent=qualified?'↓ champion.npz':'↓ best.npz'}
const q=s=>"'"+String(s).replaceAll("'","'\"'\"'")+"'",cmd=(base,args)=>base+' \\\n  '+args.join(' \\\n  ');
function nativeCommands(){
 const mode=val('nativeMode'),dev=val('nativeDevice'),out=val('nativeOut').replace(/\/$/,''),target=num('nativeTarget')/100,opp=val('nativeOpp'),w=val('nativeReward')==='custom'?weights():profiles[val('nativeReward')];
 set('installCode','python3.12 -m venv .venv\nsource .venv/bin/activate\npython scripts/install.py --device cpu\npython scripts/verify.py --device '+dev+'\npython scripts/smoke.py --device '+dev);
 const args=['--device '+dev,'--steps '+num('nativeSteps'),'--target-win-rate '+target,'--out '+q(out)];
 if(mode!=='fresh')args.push('--'+mode+' '+q(val('nativeCheckpoint')));
 if(mode!=='resume'){args.push('--hidden-layers '+val('nativeArchitecture'),'--envs '+num('nativeEnvs')+' --workers '+num('nativeWorkers'),'--phase target --target-opponent '+opp,'--reward v2 --reward-weights '+q(JSON.stringify(w)),'--validation-trials '+num('nativeVal'),'--stop-at-target')}
 set('trainCode',cmd('python train.py',args));set('modeNote',mode==='resume'?'Full resume requires a 150-second checkpoint from this release. For prior 20-second policies or different rewards, fine-tune an NPZ actor and re-evaluate.':mode==='fresh'?'Starts a new randomly initialized actor, critic and optimizer. Use a new output folder for each architecture.':'Fine-tuning loads the actor and starts a fresh critic/optimizer. Select matching or larger widths. For a smaller actor, use Train fresh actor.');
 const base=['--checkpoint '+q(out+'/best.npz'),'--opponent '+opp,'--trials '+num('nativeTrials')+' --seed '+num('nativeSeed'),'--require-win-rate '+target,'--out '+q(out+'/test_'+opp+'.csv')];if(mode!=='resume')base.splice(3,0,'--reward v2 --reward-weights '+q(JSON.stringify(w)));
 set('testCode',cmd('python test.py',base));
 set('exportCode','python demo.py --checkpoint '+q(out+'/best.npz')+' --opponent '+opp+' --headless --out '+q(out+'/replay.html')+'\nopen '+q(out+'/replay.html')+'\n\npython export.py --checkpoint '+q(out+'/best.npz')+' --out '+q(out+'/zumo_actor.h'));
 for(const id of ['nativeEnvs','nativeWorkers','nativeReward','nativeVal','nativeArchitecture'])$(id).disabled=mode==='resume';$('nativeCheckpoint').disabled=mode==='fresh';
}
$('nativeMode').onchange=()=>{$('nativeCheckpoint').value=val('nativeMode')==='resume'?'runs/m3_v3/latest.pt':'policies/seed.npz';nativeCommands()};
document.querySelectorAll('#mac input:not([type=file]),#mac select').forEach(el=>el.addEventListener('input',nativeCommands));
document.querySelectorAll('.copy').forEach(b=>b.onclick=async()=>{try{await navigator.clipboard.writeText($(b.dataset.copy).textContent);b.textContent='Copied';setTimeout(()=>b.textContent='Copy',1200)}catch{b.textContent='Select text to copy'}});
$('csvFile').onchange=async()=>{const f=$('csvFile').files[0];if(!f)return;try{const lines=(await f.text()).trim().split(/\r?\n/),headers=lines.shift().split(',').map(s=>s.trim()),rows=lines.map(l=>Object.fromEntries(l.split(',').map((x,i)=>[headers[i],x.trim()])));if(headers.includes('win_rate'))set('csvInfo',rows.map(x=>x.opponent+': '+pct(Number(x.win_rate))+' wins · W/L/D '+[x.wins,x.losses,x.draws].join('/')+' · '+(Number(x.win_rate)>=num('nativeTarget')/100?'TARGET MET':'TARGET NOT MET')).join(' | '));else if(headers.includes('result')){let wins=rows.filter(x=>x.result==='win').length,losses=rows.filter(x=>x.result==='loss').length;set('csvInfo',pct(wins/rows.length)+' wins · W/L/D '+[wins,losses,rows.length-wins-losses].join('/'))}else throw Error('Expected an evaluation summary or match CSV')}catch(e){set('csvInfo',e.message)}};
setupRewardChart(download);drawArena();drawChart();bars('motors',motorLabels,[0,0],true);bars('sensors',sensorLabels,[]);nativeCommands();enable();
