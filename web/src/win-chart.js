import {VALIDATION_TRIALS,REQUIRED_ROUNDS,validationKey,requiredWins} from './validation.js';
const $=id=>document.getElementById(id),set=(id,text)=>$(id).textContent=text;
const pct=v=>Number.isFinite(v)&&v>=0?(v*100).toFixed(1)+'%':'—';
const tally=p=>p.wins+' W / '+p.losses+' L / '+p.draws+' D';
export function completedHistory(stats,c){return stats.bestKey===validationKey(c)?(stats.history||[]):[]}
function draw(hist,target){
 const cv=$('chart'),c=cv.getContext('2d'),w=cv.width,h=cv.height,l=54,r=w-31,t=18,b=h-39;
 const min=hist[0]?.serial??0,end=hist.at(-1)?.serial??0,max=end>min?end:min+1;
 const x=v=>hist.length&&end===min?(l+r)/2:l+(r-l)*(v-min)/(max-min),y=v=>b-(b-t)*Math.max(0,Math.min(1,v));
 c.clearRect(0,0,w,h);c.fillStyle='#111b24';c.fillRect(0,0,w,h);c.font='12px system-ui';c.textAlign='right';c.textBaseline='middle';
 for(const rate of [0,.25,.5,.75,1]){c.strokeStyle='#30424e';c.beginPath();c.moveTo(l,y(rate));c.lineTo(r,y(rate));c.stroke();c.fillStyle='#a5b7c1';c.fillText(Math.round(rate*100)+'%',l-6,y(rate))}
 // Target is shown even before any measured results; not fabricated learner data.
 c.strokeStyle='#ffad72';c.setLineDash([6,5]);c.lineWidth=2;c.beginPath();c.moveTo(l,y(target));c.lineTo(r,y(target));c.stroke();c.setLineDash([]);c.lineWidth=1;
 c.font='bold 12px system-ui';c.textAlign='right';c.textBaseline='bottom';c.fillStyle='#ffad72';c.fillText('Target '+Math.round(target*100)+'%',r-3,Math.max(t+13,y(target)-4));
 const plot=(key,color,dash=[])=>{if(!hist.length)return;c.strokeStyle=color;c.fillStyle=color;c.lineWidth=2;c.setLineDash(dash);c.beginPath();hist.forEach((p,i)=>{const xx=x(p.serial),yy=y(p[key]);i?c.lineTo(xx,yy):c.moveTo(xx,yy)});c.stroke();c.setLineDash([]);for(const p of hist){c.beginPath();c.arc(x(p.serial),y(p[key]),3.9,0,Math.PI*2);c.fill()}};
 plot('best','#7ee2c4',[4,3]);plot('rate','#5dd0f0');
 c.font='12px system-ui';c.fillStyle='#a5b7c1';c.textBaseline='top';c.textAlign='left';c.fillText(min.toLocaleString(),l,b+6);if(end!==min){c.textAlign='right';c.fillText(end.toLocaleString(),r,b+6)}c.textAlign='center';c.fillText('Completed validation round (CSV includes PPO steps)',w/2,h-18);
 if(!hist.length){c.fillStyle='#a5b7c1';c.textBaseline='middle';c.fillText('No completed validation · Validate now or Train',w/2,(b+t)/2)}
 else if(hist.length===1){c.fillStyle='#c6e8f3';c.textBaseline='bottom';c.fillText(pct(hist[0].rate),x(hist[0].serial),Math.max(t+14,y(hist[0].rate)-8))}
}
export function renderWinDashboard(stats,c,progress,lastTest,testProgress){
 const target=Number.isFinite(c.target)&&c.target>0&&c.target<=1?c.target:.9, hist=completedHistory(stats,c),latest=hist.at(-1),best=hist.length?stats.bestRate:-1,stale=!hist.length&&!!stats.history?.length;
 const needed=requiredWins(target),passes=stats.bestKey===validationKey(c)?(stats.qualification||[]):[],qualified=passes.length===REQUIRED_ROUNDS;
 for(let i=0;i<REQUIRED_ROUNDS;i++){const el=$('qual'+(i+1)),row=passes[i];el.textContent=row?pct(row.winRate)+' · PASS':progress?.active&&progress.round===i+1?'Running…':'Pending';el.style.color=row?'#7ee2c4':'';}
 set('dashStreak',passes.length+' / '+REQUIRED_ROUNDS+' consecutive passes · same frozen actor');
 set('dashLatest',pct(latest?.rate));set('dashBest',pct(best));set('dashGap',best>=0?(Math.max(0,target-best)*100).toFixed(1)+' pp':'—');
 set('dashTargetLegend',Math.round(target*100)+'% target');set('dashRequired','Need '+needed+' / '+VALIDATION_TRIALS+' wins per round');
 $('targetTrackFill').style.width=best>=0?Math.min(100,best*100)+'%':'0%';$('targetMarker').style.left=target*100+'%';$('targetTrack').setAttribute('aria-valuenow',String(best>=0?best*100:0));$('targetTrack').setAttribute('aria-valuetext',best>=0?pct(best)+' best validation':'Not validated');
 const status=$('dashStatus');status.className='target-status';
 if(progress?.active){status.textContent='ROUND '+progress.round+'/'+REQUIRED_ROUNDS+' · '+progress.done+'/'+progress.trials;status.classList.add('warn');set('dashValidationProgress',(progress.done?tally(progress)+' · '+pct(progress.winRate)+' provisional':'Starting matches against '+progress.opponent)+' · not final until all '+progress.trials+' finish.')}
 else if(stale){status.textContent='SETTINGS CHANGED · REVALIDATE';status.classList.add('warn');set('dashValidationProgress','Prior validation used different reward, opponent, target or qualification protocol. Train or Validate now.')}
 else if(latest){status.textContent=qualified?'QUALIFIED · 3/3 PASSED':passes.length?'QUALIFYING · '+passes.length+'/3 PASSED':'TARGET NOT YET QUALIFIED';status.classList.add(qualified?'good':'warn');const row=stats.validation?.complete&&stats.bestKey===validationKey(c)?stats.validation:latest;const count=Number.isFinite(row.wins)?tally(row)+' · ':'';const extra=progress?.partial?' · Last round paused before completion.':'';set('dashValidationProgress',count+(row.opponent||c.opponent)+' · '+(qualified?'This actor passed all three rounds; save champion and run independent test.':passes.length?'Continue qualification on the same actor.':'A failed round resets the streak. PPO continues until qualified.')+extra)}
 else {status.textContent='NOT VALIDATED';set('dashValidationProgress',progress?.partial?'Validation paused; no completed result. Run Validate now again.':'No measured win rate yet. Run Validate now or Train / continue.')}
 if(testProgress?.active)set('dashTestStatus','Independent test: '+testProgress.done+'/'+testProgress.trials+' · '+(testProgress.done?tally(testProgress)+' · '+pct(testProgress.winRate)+' provisional':'starting')+'.');
 else if(lastTest){const r=lastTest.result,met=r.complete&&r.winRate>=lastTest.target;set('dashTestStatus','Last independent test: '+pct(r.winRate)+' ('+r.wins+'/'+r.trials+') · '+(r.complete?met?'TARGET MET':'TARGET NOT MET':'PARTIAL')+' at '+Math.round(lastTest.target*100)+'% · '+r.opponent+' · seed '+r.seed+'.')}
 else set('dashTestStatus','Independent test: not run. Need '+Math.ceil(target*c.trials-1e-9)+' / '+c.trials+' wins at this target; validation alone does not prove it.');
 $('winCSV').disabled=!hist.length;
 draw(hist,target)
}
