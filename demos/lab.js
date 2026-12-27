'use strict';
const $ = id => document.getElementById(id);
const examples = window.examples;
const inputs = [['M','MobileNet'],['V','ViT-B'],['D','DINOv2']];
const target = ['task','Optimize',[['pos','Position'],['ang','Orientation']]];
const perception = ['map','Perception',[['0','Initial'],['+','Refined']]];
const readout = ['head','Calibration',[['roll','Forecast'],['real3','Observed']]];
const topics = {
  single: {
    ref:'§4.3 & §4.4  /  Single decision · J', title:'One forecast, two objectives',
    question:'Choose what the block should match and inspect the selected push.',
    fields:[target,perception,readout],
    tag:m => ((m.map==='0' ? {roll:'C',real3:'B'} : {roll:'F',real3:'E'})[m.head])+'.'+m.task,
    note:'Both tasks use the same 64 candidate trajectories. The two readouts were fitted on different calibration inputs.',
    context:'The first seed illustrates a disagreement between the position and orientation objectives. A small position error can coincide with a large angle error. Toggle the objective to see both outcomes.'
  },
  transfer: {
    ref:'§4.4  /  Nine routes · 512 shared starts', title:'Mix observation and goal encoders',
    question:'Send the current frame and target through different frozen visual encoders.',
    fields:[['obs','Observation',inputs],['goal','Goal',inputs],target,readout],
    tag:m=>m.obs+m.goal+'_'+m.head+'.'+m.task,
    note:'DINOv2, MobileNet and ViT-B share one frozen predictor. The first letter denotes the observation and the second denotes the goal.',
    context:'All nine combinations use the same candidate commands. A goal-encoder change reuses the forecast bank for the current observation. The nine-route analysis is descriptive.'
  },
  retarget: {
    ref:'§4.4  /  Goal reuse · 512 shared starts', title:'Choose a new target',
    question:'Keep the observation, forecast bank and available actions fixed.',
    fields:[['g','Target',[['0','Original'],['1','Alternate']]],target,['arch','Readout',[['roll','Factorized'],['joint','Joint']]]],
    tag:m=>m.arch+m.g+'.'+m.task,
    note:'The factorized readout reuses all 64 five-dimensional candidate vectors. Only the target vector changes.',
    context:'The same pusher endpoint is enforced for both goals and every command. The joint head recomputes candidate scores with the new goal. Both heads reuse world forecasts.'
  },
  matching: {
    ref:'§4.6  /  Cross-calibration · 1,536 independent starts', title:'Pair perception with a readout',
    question:'Change perception and readout calibration independently during five rounds of control.',
    fields:[perception,['cal','Readout fit',[['R0','Original R₀'],['R+','Recalibrated R₊']]]],
    tag:m=>((m.map==='0'?{'R0':'C','R+':'X'}:{'R0':'F','R+':'Y'})[m.cal])+'.pos',
    note:'C and Y use matched maps and readouts. F and X cross them. The confirmation endpoint is position only.',
    context:'Across the confirmation cohort the matching interaction was +2.044 px. The C minus Y gain was −0.265 px and its adjusted interval included zero. Changes here select a complete recorded policy. After actions diverge each policy observes its own simulator state.'
  }
};
let topic='single',sample=0,model={},step=25,round=0,timer=null;
const row=()=>examples[topic][sample];
const policy=()=>row().policies[topics[topic].tag(model)];
const groupButton=(label,value,on,callback)=>{
  const button=document.createElement('button');button.textContent=label;button.value=value;
  button.setAttribute('aria-pressed',String(on));button.addEventListener('click',callback);return button;
};
function openTopic(name){
  stop();topic=name;sample=0;step=25;round=0;const t=topics[name];
  document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.id===topic)));
  for(const k of ['ref','title','question','context'])$(k).textContent=t[k];
  $('policyNote').textContent=t.note;
  $('seed').replaceChildren(...examples[topic].map((r,i)=>new Option(r.seed,i)));
  model=Object.fromEntries(t.fields.map(([k,,v])=>[k,v[0][0]]));
  $('fields').replaceChildren();
  for(const [key,label,choices] of t.fields){
    const field=document.createElement('div');field.className='field';
    const l=document.createElement('div');l.textContent=label;l.className='label';field.append(l);
    const options=document.createElement('div');options.className='options';options.setAttribute('role','group');options.setAttribute('aria-label',label);
    for(const [k,caption] of choices)options.append(groupButton(caption,k,model[key]===k,()=>{
      stop();model[key]=k;for(const button of options.children)button.setAttribute('aria-pressed',String(button.value===k));refresh();
    }));
    field.append(options);$('fields').append(field);
  }
  refresh();
}
function refresh(){
  const p=policy(),tag=topics[topic].tag(model);
  $('condition').textContent=tag;
  $('position').textContent=p.error[0].toFixed(2);$('angle').textContent=p.error[1].toFixed(2);
  const offset={single:91300000,transfer:83920000,retarget:83920000,matching:95200000}[topic];
  $('cmd').textContent='python reproduce.py --experiment '+topic+' --mode small --start '+(row().seed-offset)+' --count 1 --output outputs/example-'+row().seed+'-'+topic;
  $('rounds').replaceChildren();
  if(p.rounds.length>1)p.rounds.forEach((_,i)=>$('rounds').append(groupButton('Round '+(i+1),i,i===round,()=>{
    stop();round=i;step=5*(round+1);refresh();
  })));
  plot();draw();
}
function plot(){
  const d=policy().rounds[round],winner=d.action,values=d.scores,max=Math.max(...values);
  $('which').textContent='Selected #'+winner;
  $('bars').innerHTML=values.map((v,i)=>{
    const h=Math.max(2,76*v/max),x=i*6.87;return '<rect x="'+x+'" y="'+(96-h)+'" width="5.25" height="'+h+'" rx="1.7" fill="'+(i===winner?'#007b59':'#b8cfcd')+'"><title>#'+i+' · '+v.toFixed(3)+'</title></rect>';
  }).join('')+'<path d="M'+(winner*6.87+.3)+' 7 l5 0 -2.5 5Z" fill="#007b59"/>';
  $('explain').textContent='The lowest cost wins. '+(topic==='matching'?'The policy executes five controls from a 25-step forecast.':'The policy executes the selected 25-step command.');
}
function block(p,style){return '<path transform="translate('+p[2]+' '+p[3]+') rotate('+(p[4]*180/Math.PI)+')" d="M-60 0 H60 V30 H15 V120 H-15 V30 H-60Z" '+style+' stroke-linejoin="round"/>';}
function path(states,color,dash){
  const points=states.map(s=>s[2]+','+s[3]).join(' ');
  return '<polyline points="'+points+'" stroke="'+color+'" stroke-width="3" fill="none" stroke-dasharray="'+dash+'" stroke-linecap="round" stroke-linejoin="round"/>';
}
function dot(x,y,r,c){return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="white" stroke-width="1.6"/>';}
function draw(){
  const r=row(),p=policy(),states=[r.start,...p.trajectory],cur=states[step];
  const goal=model.g==='1'?r.goal2:r.goal,origin=states[round*5];
  const predictions=p.rounds[round].probe.map(s=>[0,0,s[0],s[1],Math.atan2(s[3],s[2])]);
  const actual=states.slice(0,step+1);const shadow='fill="#718c91" fill-opacity=".08" stroke="#789298" stroke-width="1.6" stroke-dasharray="4 4"';
  $('stage').innerHTML=[block(r.start,shadow),block(goal,'fill="#b1efda" fill-opacity=".72" stroke="#007f60" stroke-width="2" stroke-dasharray="5 4"'),
    path(states,'#b2c4c7','3 6'),block(cur,'fill="#2e4d59" fill-opacity=".88" stroke="#1d414c" stroke-width="1.7"'),
    path(actual,'#007054','none'),path([origin,...predictions],'#c6671b','5 5'),
    predictions.map(v=>dot(v[2],v[3],3.6,'#d57628')).join(''),dot(goal[2],goal[3],4.2,'#369c7e'),dot(cur[2],cur[3],4.6,'#007054'),
    dot(cur[0],cur[1],15,'#4574d5')].join('');
  $('frame').textContent='Step '+step+'   ·   '+(topic==='matching'?'Predict '+(round*5+5)+'–'+(round*5+25):'25 controls');
  $('time').value=step;$('timeOut').value=step+' / 25';
}
function setStep(i){step=i;const next=topic==='matching'?Math.min(4,Math.max(0,Math.ceil(i/5)-1)):0;
  if(next!==round){round=next;refresh();}else draw();
}
function stop(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent='Play';}
$('time').addEventListener('input',e=>{stop();setStep(Number(e.target.value));});
$('play').addEventListener('click',()=>{
  if(timer!==null){stop();return;}
  if(step===25)setStep(0);$('play').textContent='Pause';
  timer=setInterval(()=>{setStep(step+1);if(step>=25)stop();},145);
});
$('seed').addEventListener('change',e=>{stop();sample=Number(e.target.value);refresh();});
document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',()=>openTopic(b.dataset.id)));
openTopic('single');
