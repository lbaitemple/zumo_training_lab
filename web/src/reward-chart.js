import {CONTROL_DT,MATCH_SECONDS,clock} from './match.js';
const $=id=>document.getElementById(id);
export const TERM_LABELS={time:'Time penalty',heading:'Heading',approach:'Approach',push:'Push progress',contact:'Contact',stalemate:'Stalemate',boundary:'Boundary progress',edge:'Edge penalty',turn:'Turning',terminal:'Terminal',clip_adjustment:'Clipping adjustment'};
const palette=['#a8b9c6','#bf9cff','#52bcff','#ffb16f','#ffdf72','#f38eaa','#75d9ae','#d18b6a','#a4a2ff','#f27a78','#83cbd3'];
const components=Object.keys(TERM_LABELS);
const series=[{key:'reward',label:'Actual total reward',color:'#5dd0f0',get:r=>r.reward},...components.map((key,i)=>({key,label:TERM_LABELS[key],color:palette[i],get:r=>r.terms[key]??0}))];
const cumulative={key:'total',label:'Cumulative reward',color:'#7ee2c4',get:r=>r.total};
let current=null,liveSamples=null,completed=null,lastTraining=null,trainingComplete=null,follow=true,selectedIndex=0,pending=false,chartRange=null;
const chosen=()=>({completed,training:lastTraining,trainingComplete})[$('traceView').value]??($('traceView').value==='live'?current:null);
function schedule(){if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;paint()})}}
export function clearRewardTraces(){current=null;liveSamples=null;completed=null;lastTraining=null;trainingComplete=null;follow=true;selectedIndex=0;schedule()}
export function traceMessage(m){
 if(m.type==='traceStart'){current={...m,rows:[]};if($('traceView').value==='live'||$('traceView').value==='training'&&m.mode==='Training arena 1'){follow=true;selectedIndex=0}}
 if(m.type==='traceSteps'&&current?.id===m.id){for(const row of m.rows){if(row.step>current.rows.length)current.rows.push(row);if(current.rows.length)liveSamples=current;if(current.mode==='Training arena 1')lastTraining=current;if(row.done){completed={...current,rows:current.rows.slice()};if(current.mode==='Training arena 1')trainingComplete=completed;if(['completed','trainingComplete'].includes($('traceView').value)){follow=true;selectedIndex=completed.rows.length-1}}}}
 schedule()
}
function range(rows,mode=$('traceRange').value){
 const end=rows.at(-1)?.time||0;
 if(mode==='full')return [0,MATCH_SECONDS];
 if(mode==='recent')return [Math.max(0,end-10),Math.max(10,end)];
 const max=Math.min(MATCH_SECONDS,Math.max(1,Math.ceil(end/(end>30?10:end>5?5:1))*(end>30?10:end>5?5:1)));
 return [0,max]
}
function graph(id,rows,curves,xr,selected){
 const cv=$(id),c=cv.getContext('2d'),w=cv.width,h=cv.height,l=65,r=w-18,t=16,b=h-42,visible=rows.filter(row=>row.time>=xr[0]&&row.time<=xr[1]);
 const x=secs=>l+(r-l)*(secs-xr[0])/(xr[1]-xr[0]);
 let min=0,max=0;for(const row of visible)for(const s of curves){const v=s.get(row);if(Number.isFinite(v)){min=Math.min(min,v);max=Math.max(max,v)}}if(max-min<.0001){min=-.05;max=.05}else{const pad=(max-min)*.08;min-=pad;max+=pad}
 const y=v=>b-(b-t)*(v-min)/(max-min);
 c.clearRect(0,0,w,h);c.fillStyle='#111b24';c.fillRect(0,0,w,h);c.font='12px system-ui';c.textAlign='right';c.textBaseline='middle';
 for(let i=0;i<=4;i++){const v=min+(max-min)*i/4,yy=y(v);c.strokeStyle='#30424e';c.beginPath();c.moveTo(l,yy);c.lineTo(r,yy);c.stroke();c.fillStyle='#a5b7c1';c.fillText(Math.abs(v)<.00001?'0':v.toFixed(Math.max(Math.abs(min),Math.abs(max))<1?3:1),l-7,yy)}
 c.strokeStyle='#647c88';c.beginPath();c.moveTo(l,y(0));c.lineTo(r,y(0));c.stroke();
 c.textAlign='center';c.textBaseline='top';for(let i=0;i<=5;i++){const v=xr[0]+(xr[1]-xr[0])*i/5,xx=x(v);c.fillStyle='#a5b7c1';c.fillText(v.toFixed(v%1===0?0:1)+'s',xx,b+8)}
 c.fillStyle='#a5b7c1';c.fillText('Simulated match time',w/2,h-17);
 c.save();c.beginPath();c.rect(l,t,r-l,b-t);c.clip();for(const s of curves){if(!visible.length)continue;c.strokeStyle=s.color;c.fillStyle=s.color;c.lineWidth=s.key==='reward'||s.key==='total'?2.2:1.4;c.beginPath();visible.forEach((row,i)=>{const xx=x(row.time),yy=y(s.get(row));if(i===0)c.moveTo(xx,yy);else c.lineTo(xx,yy)});c.stroke();if(visible.length===1){c.beginPath();c.arc(x(visible[0].time),y(s.get(visible[0])),3,0,Math.PI*2);c.fill()}}
 if(selected&&selected.time>=xr[0]&&selected.time<=xr[1]){c.strokeStyle='#dce7eb';c.lineWidth=1;c.setLineDash([4,4]);c.beginPath();c.moveTo(x(selected.time),t);c.lineTo(x(selected.time),b);c.stroke();c.setLineDash([]);for(const s of curves){c.fillStyle=s.color;c.beginPath();c.arc(x(selected.time),y(s.get(selected)),3,0,Math.PI*2);c.fill()}}c.restore();
 if(!visible.length){c.fillStyle='#a5b7c1';c.textAlign='center';c.textBaseline='middle';c.fillText('Play a match or start training to see reward samples',w/2,h/2)}
}
const numText=v=>Number(v).toFixed(4);
function paint(){
 const live=current?.rows.length?current:liveSamples,liveRows=live?.rows||[],liveLast=liveRows.at(-1);
 const liveRange=range(liveRows,'auto');graph('liveRewardChart',liveRows,[series[0]],liveRange,liveLast);
 $('liveRewardMode').textContent=live?live.mode:'Waiting for match';$('liveRewardValue').textContent=liveLast?numText(liveLast.reward):'—';$('liveReturnValue').textContent=liveLast?numText(liveLast.total):'—';
 $('liveRewardSteps').textContent=liveRows.length.toLocaleString()+' / 1,500';
 $('liveRewardHint').textContent=liveLast?(liveLast.done?liveLast.result.toUpperCase()+' · completed at ':'Recorded through ')+clock(liveLast.time)+' / 2:30.0 · '+live.opponent+(current&&current.id!==live.id?' · preparing next match':''):'Press Play match or Train / continue to draw actual reward values.';
 const tr=chosen(),rows=tr?.rows||[],last=rows.at(-1);if(follow)selectedIndex=Math.max(0,rows.length-1);else selectedIndex=Math.min(selectedIndex,Math.max(0,rows.length-1));
 const selected=rows[selectedIndex],slider=$('traceSlider');slider.max=Math.max(0,rows.length-1);slider.value=selectedIndex;slider.disabled=!rows.length;$('traceFollow').disabled=!rows.length;$('traceCSV').disabled=!rows.length;
 $('traceSource').textContent=tr?tr.mode+' · opponent '+tr.opponent+' · '+(last?.done?last.result.toUpperCase():'Match in progress / paused')+' · '+rows.length.toLocaleString()+' / 1,500 recorded steps'+(last?' · '+clock(last.time)+' of 2:30.0':''):'Waiting for match data.';
 $('traceStep').textContent=selected?'Step '+selected.step+' · '+selected.time.toFixed(1)+' s':'No samples';
 const mode=$('traceSeries').value,curves=mode==='all'?[...series.slice(1),series[0]]:series.filter(s=>s.key===mode);
 chartRange=range(rows);graph('rewardChart',rows,curves,chartRange,selected);graph('returnChart',rows,[cumulative],chartRange,selected);
 const legend=$('rewardLegend');legend.replaceChildren();for(const s of curves){const item=document.createElement('span'),dot=document.createElement('i');dot.style.background=s.color;item.append(dot,document.createTextNode(s.label));legend.append(item)}
 const metrics=$('traceValues');metrics.replaceChildren();for(const [key,label] of [['reward','Actual reward'],['total','Cumulative return'],...Object.entries(TERM_LABELS)]){const div=document.createElement('div'),lab=document.createElement('span'),v=document.createElement('strong');lab.textContent=label;const n=selected?(key==='reward'||key==='total'?selected[key]:selected.terms[key]??0):null;v.textContent=n===null?'—':numText(n);if(n!==null)v.className=n>0?'positive':n<0?'negative':'';div.append(lab,v);metrics.append(div)}
}
export function setupRewardChart(download){
 for(const s of series.slice(1)){const opt=document.createElement('option');opt.value=s.key;opt.textContent=s.label;$('traceSeries').append(opt)}
 for(const id of ['traceSeries','traceRange'])$(id).onchange=schedule;
 $('traceView').onchange=()=>{follow=true;schedule()};$('traceSlider').oninput=()=>{follow=false;selectedIndex=Number($('traceSlider').value);schedule()};$('traceFollow').onclick=()=>{follow=true;schedule()};
 for(const id of ['rewardChart','returnChart'])$(id).addEventListener('pointerdown',e=>{const tr=chosen();if(!tr?.rows.length||!chartRange)return;const rect=$(id).getBoundingClientRect(),x=(e.clientX-rect.left)*$(id).width/rect.width,sec=chartRange[0]+Math.max(0,Math.min(1,(x-65)/($(id).width-83)))*(chartRange[1]-chartRange[0]);selectedIndex=Math.max(0,Math.min(tr.rows.length-1,Math.round(sec/CONTROL_DT)-1));follow=false;schedule()});
 $('traceCSV').onclick=()=>{const tr=chosen();if(!tr?.rows.length)return;const header=['mode','opponent','match_id','learner_side','step','sim_time_seconds','actual_reward','cumulative_return',...components,'done','result'];const lines=tr.rows.map(r=>[tr.mode,tr.opponent,tr.id,tr.side,r.step,r.time.toFixed(1),r.reward,r.total,...components.map(k=>r.terms[k]??0),r.done,r.result||''].join(','));download('zumo_reward_trace_'+tr.id+'.csv',[header.join(','),...lines].join('\n')+'\n','text/csv')};
 schedule()
}
