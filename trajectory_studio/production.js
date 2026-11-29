'use strict';
const el = id => document.getElementById(id);
const value = id => el(id).value;
let model, parts = {}, rectangles = [], snapshot, fileRevision = 0, orderRevision = 0;
let catalog = {assets: [], skills: []};
async function request(url, data, key) {
  const response = await fetch(url, data === undefined ? {} : {method: 'POST', headers: {
    'Content-Type':'application/json', ...(key ? {'Idempotency-Key':key} : {}),
    ...(localStorage.getItem('genieTrial') && url.startsWith('/v1/production/') ?
      {'X-Genie-Trial':localStorage.getItem('genieTrial')}:{})}, body:JSON.stringify(data)});
  const body = await response.json();
  if (!response.ok) throw Error([body.code, body.reason || body.message || body.error || JSON.stringify(body)].filter(Boolean).join(' · '));
  return body;
}
function options(id, items, blank) {
  const select = el(id), previous = select.value;
  select.replaceChildren();
  if (blank) select.add(new Option(blank, ''));
  for (const [id, name] of items) select.add(new Option(name,id));
  if ([...select.options].some(x => x.value === previous)) select.value = previous;
}
async function library() {
  catalog = await request('/v1/production/catalog');
  for (const [id, field] of [['workpiece','grasp'],['reference','placement_slot']]) {
    options(id, catalog.assets.filter(x => x[field]).map(x => [x.asset_id, x.aliases[0]+' · '+x.asset_id.slice(-8)]));
  }
  options('skill', catalog.skills.map(x => [x.version, x.name+' · '+x.version.slice(-8)]), '仅放置');
  options('libraryAsset',Object.entries(catalog.library).map(([key,names])=>[key,names[0]+' · '+key]),'选择库内器材');
  options('bindingAction',Object.entries(catalog.actions).filter(([k]) => k!=='press_plunger').map(([k])=>[k,k]),'无');
  bindingFields();
  if (!el('rows').children.length) addStep();
  suggest();
}
function suggest() {
  const asset = id => catalog.assets.find(x => x.asset_id === value(id))?.aliases[0];
  const recipe = catalog.skills.find(x => x.version === value('skill'));
  if (asset('reference') && asset('workpiece')) el('instruction').value = '用 G2 右臂把'+asset('workpiece')+'放到'+asset('reference')+'上'+(recipe ? '，再执行'+recipe.name : '')+'。';
  invalidate();
}
function invalidate() { orderRevision++; snapshot = null; el('produce').disabled = true; el('preview').textContent = ''; }
function draw() {
  const canvas = el('modelView'), ctx = canvas.getContext('2d');
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const entries = Object.entries(parts).filter(([,p]) => p.lower);
  rectangles = [];
  if (!entries.length) return;
  const lo = [0,1].map(i => Math.min(...entries.map(([,p]) => p.lower[i])));
  const hi = [0,1].map(i => Math.max(...entries.map(([,p]) => p.upper[i])));
  const scale = Math.min(490/Math.max(.001,hi[0]-lo[0]),170/Math.max(.001,hi[1]-lo[1]));
  for (const [name,p] of entries) {
    const x = 15+(p.lower[0]-lo[0])*scale, y = 15+(hi[1]-p.upper[1])*scale;
    rectangles.push({name,x,y,w:Math.max(2,(p.upper[0]-p.lower[0])*scale),h:Math.max(2,(p.upper[1]-p.lower[1])*scale)});
  }
  rectangles.sort((a,b) => b.w*b.h-a.w*a.h);
  for (const r of rectangles) {
    ctx.fillStyle = r.name === value('feature') ? '#55a68f80' : '#c3d3c825';
    ctx.strokeStyle = r.name === value('feature') ? '#096554' : '#788d82';
    ctx.fillRect(r.x,r.y,r.w,r.h); ctx.strokeRect(r.x,r.y,r.w,r.h);
  }
}
el('modelView').onclick = e => {
  const box = e.target.getBoundingClientRect(), x = (e.clientX-box.left)*520/box.width, y = (e.clientY-box.top)*200/box.height;
  const hit = [...rectangles].reverse().find(r => x>=r.x && x<=r.x+r.w && y>=r.y && y<=r.y+r.h);
  if (hit) { el('feature').value = hit.name; draw(); }
};
el('adopt').onclick=async()=>{
  try {
    const result=await request('/v1/production/adopt',{asset_id:value('libraryAsset')});
    el('assetStatus').textContent='已引用 '+result.asset_id;await library();
  } catch(e){el('assetStatus').textContent=e.message;}
};
el('feature').onchange = draw;
el('file').onchange = async () => {
  const current = ++fileRevision, file = el('file').files[0]; model = null; parts = {}; draw();
  if (!file) return;
  try {
    if (file.size > 35*1024*1024) throw Error('单文件最大 35 MiB');
    const reader = new FileReader();
    const encoded = await new Promise((resolve,reject) => {reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=reject;reader.readAsDataURL(file);});
    const payload = {filename:file.name, content:encoded}, inspected = await request('/v1/production/inspect', payload);
    if (current !== fileRevision) return;
    model = payload; parts = inspected.prims;
    const items = Object.entries(parts);
    options('body',items.filter(([n,p]) => !n.includes('/') && p.lower).map(([n])=>[n,n]));
    options('feature',items.filter(([,p])=>p.lower).map(([n])=>[n,n]));
    options('actuator',items.filter(([n,p])=>!n.includes('/') && p.lower).map(([n])=>[n,n]),'无');
    options('joint',items.filter(([,p])=>p.type==='PhysicsPrismaticJoint').map(([n])=>[n,n]),'无');
    bindingFields();draw(); el('assetStatus').textContent = '已读取 '+items.length+' 个部件';
  } catch(e) { el('assetStatus').textContent=e.message; }
};
function form(id, status, fn) {
  el(id).onsubmit = async e => { e.preventDefault(); const btn=e.submitter; btn.disabled=true;
    try {el(status).textContent='处理中…'; await fn();} catch(err){el(status).textContent=err.message;}
    finally{btn.disabled=false;}
  };
}
function bindingFields() {
  const group=el('bindingFields'); group.replaceChildren();
  const action=catalog.actions?.[value('bindingAction')];
  if (!action) return;
  for (const field of action.binding_fields) {
    const label=document.createElement('label');label.textContent=field;
    const input=document.createElement(field==='prim'?'select':'input');input.dataset.field=field;
    if (field==='prim') for (const name of Object.keys(parts)) input.add(new Option(name,name));
    label.append(input);group.append(label);
  }
}
el('bindingAction').onchange=bindingFields;
function readBindings() {
  const action=value('bindingAction');if (!action) return {};
  const fields={};
  for (const input of el('bindingFields').querySelectorAll('[data-field]')) {
    let val=input.value;
    if (input.dataset.field!=='prim') {try {val=JSON.parse(val);} catch{/* text-valued binding */}}
    fields[input.dataset.field]=val;
  }
  return {bindings:{[action]:fields}};
}
function addStep() {
  if (el('rows').children.length>=4) return;
  const row=document.createElement('fieldset'), label=document.createElement('label'), select=document.createElement('select');
  label.textContent='控制动作';label.append(select);
  for (const name of Object.keys(catalog.actions)) select.add(new Option(name,name));
  const fields=document.createElement('div'), remove=document.createElement('button');
  remove.type='button';remove.textContent='移除动作';remove.onclick=()=>row.remove();
  const render=()=>{
    fields.replaceChildren();
    for(const [key,rule] of Object.entries(catalog.actions[select.value]?.criteria||{})) {
      const label=document.createElement('label'),input=document.createElement('input');
      label.textContent=key+' ('+rule.unit+')';input.type='number';input.step='any';input.min=rule.min;input.max=rule.max;
      input.dataset.criterion=key;label.append(input);fields.append(label);
    }
  };
  select.onchange=render;render();row.append(label,fields,remove);el('rows').append(row);
}
el('addStep').onclick=addStep;
el('recipeMode').onchange=()=>{el('stepsSpec').hidden=value('recipeMode')!=='steps';el('textSpec').hidden=!el('stepsSpec').hidden;};
form('equipment','assetStatus',async () => {
  if (!model) throw Error('请先上传并读取模型');
  const asset = await request('/v1/production/assets',{name:value('assetName'),role:value('role'),model,body:value('body'),
    feature:value('feature'),actuator:value('actuator'),joint:value('joint'),...readBindings(),
    ...(el('colliders').checked ? {build_colliders:true}:{}), ...(value('mass') ? {body_mass_kg:+value('mass')}:{}),
    ...(value('direction') ? {slider:{direction:value('direction'),travel_mm:Number(value('travel')||NaN),
      moving_mass_kg:Number(value('movingMass')||NaN),stiffness_n_m:Number(value('stiffness')||NaN),
      damping_ns_m:Number(value('damping')||NaN)}}:{})});
  el('assetStatus').textContent='已登记 '+asset.asset_id; await library();
});
form('recipe','skillStatus',async () => {
  const limits={stroke:+value('stroke'),reset:+value('resetLimit'),drift:+value('drift')};
  const steps=value('recipeMode')==='text'?[]:[...el('rows').children].map(row=>{
    const action=row.querySelector('select').value;
    const criteria={};
    for (const input of row.querySelectorAll('[data-criterion]')) {
      if (!input.value.trim()) throw Error('请填写 '+input.dataset.criterion);
      criteria[input.dataset.criterion]=+input.value;
    }
    return {action,criteria,...(action==='press_plunger'?{limits_mm:limits}:{})};
  });
  const skill = await request('/v1/production/skills',{name:value('recipeName'),...(value('recipeMode')==='text' ?
    {specification:value('specification'),limits_mm:limits}:{steps})});
  el('skillStatus').textContent='已登记 '+skill.version; await library(); el('skill').value=skill.version; suggest();
});
for (const id of ['workpiece','reference','skill']) el(id).onchange = suggest;
el('orderForm').oninput = invalidate;
el('locking').onchange = () => {el('coordinates').hidden=!value('locking');};
form('orderForm','orderStatus',async () => {
  invalidate();
  const order = {workpiece:value('workpiece'),reference:value('reference'),layouts:+value('layouts'),per_layout:+value('per')};
  if (value('skill')) order.skill=value('skill');
  if (value('locking')) {
    const fields=value('xy').split(',');
    if (fields.length!==2 || fields.some(x=>!x.trim() || !Number.isFinite(Number(x)))) throw Error('请填写 X, Y 两个坐标');
    order.fixed_reference_xy_m=fields.map(Number);
  }
  const revision=orderRevision, instruction=value('instruction'), frozen=await request('/v1/production/preview',{order,instruction});
  if (revision!==orderRevision) throw Error('订单内容已更新，请重新匹配');
  snapshot={...frozen,key:crypto.randomUUID()};
  el('preview').textContent=JSON.stringify({器材:order.workpiece,托架:order.reference,步骤:['放上托架',...frozen.goal.operations],
    布局数:order.layouts,条数:frozen.requested},null,2);
  el('produce').disabled=false;el('orderStatus').textContent='能力已匹配，等待物理试跑';
});
async function refresh() {
  try {const job=await request('/studio/jobs/'+encodeURIComponent(value('jobId')));el('report').textContent=JSON.stringify(job.native?.production_report || job.result?.production_report || job,null,2);}
  catch(e){el('report').textContent=e.message;}
}
el('produce').onclick=async () => {
  const frozen=snapshot;if(!frozen)return;el('produce').disabled=true;
  try {const job=await request('/v1/jobs',{production_version:frozen.version,instruction:frozen.instruction,execute:true},frozen.key);
    el('jobId').value=job.id;localStorage.setItem('genieProductionJob',job.id);el('orderStatus').textContent='已提交 '+job.id;await refresh();}
  catch(e){el('orderStatus').textContent=e.message;el('produce').disabled=false;}
};
el('refresh').onclick=refresh;el('jobId').value=localStorage.getItem('genieProductionJob')||'';
async function trialAction(action) {
  try {
    let trial;
    if (action==='start') {
      trial=await request('/v1/production/trials',{operator:value('operator')});
      localStorage.setItem('genieTrial',trial.id);
    } else if (action==='intervention') {
      trial=await request('/v1/production/trials/intervention',{reason:value('intervention')});
    } else {
      const id=localStorage.getItem('genieTrial');
      if (!id) throw Error('请先开始冷接入测试');
      trial=await request('/v1/production/trials/'+id);
    }
    el('ledger').textContent=JSON.stringify(trial,null,2);
  } catch(e){el('ledger').textContent=e.message;}
}
el('beginTrial').onclick=()=>trialAction('start');
el('recordIntervention').onclick=()=>trialAction('intervention');
el('trialReport').onclick=()=>trialAction('report');
el('leaveTrial').onclick=()=>{localStorage.removeItem('genieTrial');invalidate();el('ledger').textContent='已退出，历史记录已保存';};
library().catch(e=>el('assetStatus').textContent=e.message);
