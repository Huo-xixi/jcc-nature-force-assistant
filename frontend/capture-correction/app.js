'use strict';

const $ = selector => document.querySelector(selector);
const SVG = 'http://www.w3.org/2000/svg';
const labels = {pending:'未处理',confirmed:'名字已确认',corrected:'身份已纠正',uncertain:'身份待定',excluded:'误检 / 非英雄'};
let data, state, frames, records, capture='capture11', frameId, selectedId, draft, temporary=null;
let dirty=false, busy=false, drawing=false, gesture=null, toastTimer, imageReady=false;

function el(tag, className, text) {
  const node=document.createElement(tag); if(className) node.className=className;
  if(text!==undefined) node.textContent=text; return node;
}
function svg(tag,attrs={},text) {
  const node=document.createElementNS(SVG,tag);
  for(const [key,value] of Object.entries(attrs)) node.setAttribute(key,String(value));
  if(text!==undefined) node.textContent=text; return node;
}
function toast(message,error=false) {
  clearTimeout(toastTimer);const node=$('#toast');node.textContent=message;
  node.classList.toggle('error',error);node.hidden=false;
  toastTimer=setTimeout(()=>node.hidden=true,error?7000:3500);
}
function saveStatus() {
  const node=$('#save-status');node.classList.toggle('dirty',dirty);node.classList.remove('error');
  node.textContent=busy?'正在保存到本机…':dirty?'有未保存修改':state?.updated_utc?
    '本机已保存 · '+new Date(state.updated_utc).toLocaleTimeString('zh-CN',{hour12:false}):'已载入本机进度 · 尚无修改';
}
function setDirty() { dirty=true;saveStatus(); }
function canLeave() {
  if(busy) {toast('正在保存，请稍候');return false;}
  return !dirty||window.confirm('当前目标有未保存的修改。放弃这些修改并继续？');
}
function getRecord(id) {
  if(temporary?.id===id) return temporary;
  if(records.has(id)) return records.get(id);
  const r=state.reviews[id];if(!r?.manual) return null;
  const f=frames.get(r.frame_id);
  return {id,frame_id:f.id,capture:f.capture,frame_name:f.name,number:r.number,xyxy:r.xyxy,
    hero_name:'unknown',candidate_name:'',accepted:false,score:0,margin:0,reference_similarity:0,
    detection_confidence:0,manual:true,crop_url:'/api/crop/'+id};
}
function frameRecords(fid) {
  const ids=[...frames.get(fid).record_ids,...Object.entries(state.reviews).filter(([,r])=>r.manual&&r.frame_id===fid).map(([id])=>id)];
  if(temporary?.frame_id===fid) ids.push(temporary.id);
  return ids.map(getRecord).filter(Boolean);
}
function review(id) {return state.reviews[id]||null;}
function isPending(id) {return !review(id)||review(id).status==='pending';}
function isChanged(r) {
  const v=review(r.id);return !!v&&(v.status==='corrected'||v.status==='excluded'||v.manual||JSON.stringify(v.xyxy)!==JSON.stringify(r.xyxy));
}
function visibleRecords() {
  const filter=$('#record-filter').value;
  return frameRecords(frameId).filter(r=>filter==='all'||filter==='pending'&&isPending(r.id)||
    filter==='named'&&r.accepted||filter==='unknown'&&!r.accepted||filter==='changed'&&isChanged(r)||
    filter==='suspect'&&data.findings[r.id]);
}
function listFrames() {return data.frames.filter(f=>f.capture===capture);}
function filteredFrames() {
  const query=$('#frame-search').value.trim(),filter=$('#frame-filter').value;
  return listFrames().filter(f=>f.name.includes(query)).filter(f=>{
    const rows=frameRecords(f.id);
    return filter==='all'||filter==='pending'&&rows.some(r=>isPending(r.id))||
      filter==='suspect'&&rows.some(r=>data.findings[r.id])||
      filter==='edited'&&rows.some(r=>review(r.id))||
      filter==='complete'&&state.frames[f.id]?.completeness_checked;
  });
}
function validBox(box) {
  const f=frames.get(frameId);return box?.length===4&&box.every(Number.isInteger)&&
    box[0]>=0&&box[1]>=0&&box[2]<=f.width&&box[3]<=f.height&&box[2]>box[0]&&box[3]>box[1];
}
function updateURL() {
  const f=frames.get(frameId),r=getRecord(selectedId),url=new URL(location.href);
  url.searchParams.set('capture',capture);url.searchParams.set('frame',f.name);
  if(r) url.searchParams.set('record',r.number);else url.searchParams.delete('record');
  history.replaceState(null,'',url);
}
function loadDraft(id) {
  selectedId=id;const r=getRecord(id),v=review(id);dirty=false;
  if(!r) {draft=null;saveStatus();return;}
  draft={status:v&&['confirmed','corrected'].includes(v.status)?'hero':v?.status||'pending',
    name:v?.name|| (r.accepted?r.hero_name:''),xyxy:[...(v?.xyxy||r.xyxy)],
    box_approved:v?.box_approved||false,note:v?.note||'',exclusion_reason:v?.exclusion_reason||'误检'};
  if(id==='new') draft.status='hero';
  saveStatus();
}
function pickRecord(id,force=false) {
  if(!force&&!canLeave()) return;
  if(id!==temporary?.id) temporary=null;
  loadDraft(id);renderStage();renderRecords();renderInspector();updateURL();
}
function pickFrame(id,preferred=null,force=false) {
  if(!force&&!canLeave()) return;
  temporary=null;drawing=false;gesture=null;
  frameId=id;capture=frames.get(id).capture;
  const rows=frameRecords(id);loadDraft(preferred&&rows.some(r=>r.id===preferred)?preferred:rows[0]?.id||null);
  renderAll();updateURL();
}
function moveFrame(direction) {
  const list=listFrames(),index=list.findIndex(f=>f.id===frameId);
  const next=list[index+direction];if(next) pickFrame(next.id);
}
function moveRecord(direction) {
  const list=visibleRecords(),index=list.findIndex(r=>r.id===selectedId);
  const next=list[index+direction];if(next) pickRecord(next.id);
}
function renderHeader() {
  document.querySelectorAll('[data-capture]').forEach(b=>b.classList.toggle('active',b.dataset.capture===capture));
  const values=Object.values(state.reviews),total=data.records.length+values.filter(r=>r.manual).length;
  const done=values.filter(r=>r.status!=='pending').length;
  $('#progress-label').textContent=`${done.toLocaleString()} / ${total.toLocaleString()} 已处理`;
  $('#progress-detail').textContent=`身份 ${values.filter(r=>r.identity_confirmed).length} · 误检 ${values.filter(r=>r.status==='excluded').length} · 待定 ${values.filter(r=>r.status==='uncertain').length}`;
  $('#progress').max=total;$('#progress').value=done;saveStatus();
}
function renderFrames() {
  const list=filteredFrames(),node=$('#frame-list');node.replaceChildren();
  $('#frame-total').textContent=`${list.length} / ${listFrames().length}`;
  for(const f of list) {
    const rows=frameRecords(f.id),done=rows.filter(r=>!isPending(r.id)).length;
    const b=el('button',f.id===frameId?'active':'');b.type='button';b.dataset.id=f.id;
    b.setAttribute('aria-current',String(f.id===frameId));
    const title=el('span','',f.name.replace('.jpg',''));title.append(el('small','',`${rows.length} 个框 · ${done} 已处理`));
    const dot=el('span','frame-dot'+(state.frames[f.id]?.completeness_checked?' done':rows.some(r=>isChanged(r))?' changed':rows.some(r=>data.findings[r.id])?' suspect':''));
    b.append(title,dot);b.addEventListener('click',()=>pickFrame(f.id));node.append(b);
  }
  if(!list.length) node.append(el('p','empty','没有匹配的截图'));
}
function renderFrame() {
  const f=frames.get(frameId),list=listFrames(),index=list.findIndex(row=>row.id===frameId);
  $('#capture-label').textContent=capture==='capture11'?'第11次采集':'第12次采集';
  $('#frame-name').textContent=f.name;$('#frame-position').textContent=`${index+1} / ${list.length}`;
  $('#prev-frame').disabled=index===0;$('#next-frame').disabled=index===list.length-1;
  const image=$('#source-image');
  if(image.dataset.frame!==frameId) {
    imageReady=false;$('#loading-image').hidden=false;image.dataset.frame=frameId;
    image.src=f.image_url;image.alt=f.capture+' '+f.name+' 原始截图';
  }
  $('#original-link').href=f.image_url;
  $('#overlay').setAttribute('viewBox',`0 0 ${f.width} ${f.height}`);
  $('#draw-mode').classList.toggle('active',drawing);
  $('#draw-mode').textContent=drawing?'取消补画 · Esc':'＋ 补画漏检';
  $('#stage-hint').textContent=drawing?'在原图上拖出漏检英雄的边界，再填写身份并保存':'点击选框 · 拖动移动 · 拖动角点调整大小';
  $('#frame-complete').checked=state.frames[f.id]?.completeness_checked||false;
  $('#frame-review-status').textContent=state.frames[f.id]?.completeness_checked?'漏检检查已记录；框与身份仍逐项确认':'整图完整性尚待检查';
  renderStage();
}
function renderStage() {
  const overlay=$('#overlay');overlay.replaceChildren();overlay.classList.toggle('drawing',drawing);
  const rows=frameRecords(frameId);$('#box-count').textContent=`${rows.length} 个目标 · ${rows.filter(r=>!isPending(r.id)).length} 已处理`;
  if(!$('#show-boxes').checked&&!drawing) return;
  const sorted=rows.filter(r=>r.id!==selectedId).concat(rows.filter(r=>r.id===selectedId));
  for(const r of sorted) {
    const v=review(r.id),box=r.id===selectedId&&draft?draft.xyxy:v?.xyxy||r.xyxy;
    if(!validBox(box)) continue;
    const [x1,y1,x2,y2]=box,selected=r.id===selectedId;
    const group=svg('g',{'data-id':r.id});
    let cls='target'+(v?.identity_confirmed?' reviewed':'')+(v?.status==='excluded'?' excluded':'')+(selected?' selected':'');
    const rect=svg('rect',{x:x1,y:y1,width:x2-x1,height:y2-y1,class:cls,'data-id':r.id,tabindex:'0',role:'button','aria-label':`选择目标 ${r.number}`});
    rect.append(svg('title',{},`#${r.number} ${v?.name||r.hero_name} · ${labels[v?.status||'pending']}`));
    group.append(rect,svg('rect',{x:x1,y:Math.max(0,y1-33),width:62,height:31,rx:3,class:'box-label'}),
      svg('text',{x:x1+5,y:Math.max(0,y1-33)+24},'#'+r.number));
    if(selected&&!drawing) {
      for(const [handle,x,y] of [['nw',x1,y1],['ne',x2,y1],['se',x2,y2],['sw',x1,y2]]) {
        group.append(svg('rect',{x:x-9,y:y-9,width:18,height:18,rx:2,class:'handle'+(['ne','sw'].includes(handle)?' alt':''),
          'data-handle':handle,'data-id':r.id}));
      }
    }
    overlay.append(group);
  }
  if(gesture?.type==='draw') {
    const [x1,y1,x2,y2]=gesture.box;
    overlay.append(svg('rect',{x:x1,y:y1,width:x2-x1,height:y2-y1,class:'target draft-box'}));
  }
}
function renderRecords() {
  const rows=visibleRecords(),node=$('#record-list');node.replaceChildren();
  $('#record-count').textContent=`${rows.length} / ${frameRecords(frameId).length}`;
  $('#empty-records').hidden=rows.length>0;
  for(const r of rows) {
    const v=review(r.id),b=el('button','target-card'+(selectedId===r.id?' active':''));b.type='button';b.dataset.id=r.id;
    b.setAttribute('aria-pressed',String(selectedId===r.id));
    if(r.id!=='new') {
      const image=el('img','thumb');image.src=r.crop_url+(r.manual?'?v='+state.revision:'');image.alt=`目标 ${r.number} 原始裁剪`;image.loading='lazy';b.append(image);
    } else { b.append(el('div','thumb','新增目标')); }
    const num=el('span','card-number','#'+r.number);num.append(el('span','',data.findings[r.id]?'疑点':r.manual?'补画':''));
    const name=v?.status==='excluded'?'非英雄 / 误检':v?.identity_confirmed?v.name:r.hero_name;
    b.append(num,el('span','card-name',name),el('span','card-status'+(v?.status==='excluded'?' excluded':isChanged(r)?' changed':v?.identity_confirmed?' reviewed':''),labels[v?.status||'pending']));
    b.addEventListener('click',()=>pickRecord(r.id));node.append(b);
  }
}
function writeBoxInputs() {
  if(!draft) return;
  ['x1','y1','x2','y2'].forEach((key,i)=>$('#'+key).value=Number.isFinite(draft.xyxy[i])?draft.xyxy[i]:'');
  $('#box-approved').checked=draft.box_approved;
}
function decisionFields() {
  const status=$('#decision').value;
  $('#name-fields').hidden=status!=='hero';$('#exclusion-fields').hidden=status!=='excluded';
  $('#box-approved').disabled=status==='excluded';
  if(status==='excluded') $('#box-approved').checked=false;
}
function renderInspector() {
  const r=getRecord(selectedId),v=r&&review(r.id);
  $('#review-fields').disabled=!r||busy;
  $('#selected-title').textContent=r?`#${r.number}${r.manual?' · 补画目标':''}`:'选择一个框';
  const badge=$('#decision-badge');badge.textContent=labels[v?.status||'pending'];badge.className='badge '+(v?.status||'pending');
  $('#original-name').textContent=r?r.manual?'人工补画':r.hero_name:'—';
  $('#original-score').textContent=r&&!r.manual?r.score.toFixed(3):'—';
  $('#candidate-line').textContent=r&&!r.manual?`候选 ${r.candidate_name||'—'} · 差值 ${r.margin.toFixed(3)} · 不同来源支持 ${r.reference_similarity.toFixed(3)}`:'相似度不是正确概率。';
  $('#finding').hidden=!r||!data.findings[r.id];$('#finding').textContent=r?data.findings[r.id]||'':'';
  $('#confirm-original').disabled=!r||!r.accepted||r.manual||busy;
  $('#reset-record').disabled=!r||!v&&r.id!=='new'||busy;
  $('#reset-record').textContent=r?.manual?'移除这个补画目标':'撤销本框全部修改';
  $('#reset-box').disabled=!r||r.manual;
  if(!draft) {drawCrop();return;}
  $('#decision').value=draft.status;$('#hero-name').value=draft.name;$('#note').value=draft.note;
  $('#exclusion-reason').value=draft.exclusion_reason||'误检';
  $('#use-candidate').hidden=!r.candidate_name;
  $('#use-candidate').textContent=r.candidate_name?'填入模型候选：'+r.candidate_name:'';
  writeBoxInputs();decisionFields();drawCrop();
}
function drawCrop() {
  const canvas=$('#crop-canvas'),ctx=canvas.getContext('2d');ctx.clearRect(0,0,canvas.width,canvas.height);
  const good=draft&&imageReady&&validBox(draft.xyxy);$('#crop-empty').hidden=!!good;
  if(!good) return;
  const [x1,y1,x2,y2]=draft.xyxy,w=x2-x1,h=y2-y1,scale=Math.min((canvas.width-30)/w,(canvas.height-24)/h);
  ctx.imageSmoothingEnabled=false;
  ctx.drawImage($('#source-image'),x1,y1,w,h,(canvas.width-w*scale)/2,(canvas.height-h*scale)/2,w*scale,h*scale);
}
function renderAll() {renderHeader();renderFrames();renderFrame();renderRecords();renderInspector();}

async function request(path,body) {
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...body,revision:state.revision})});
  const result=await response.json();if(!response.ok) throw new Error(result.error||'操作失败');return result;
}
async function saveRecord(confirmOriginal=false) {
  if(!draft||busy) return;
  if(confirmOriginal) {draft.status='hero';draft.name=getRecord(selectedId).hero_name;}
  if(!validBox(draft.xyxy)) {toast('请填写位于原图内的有效整数坐标',true);return;}
  if(draft.status==='hero'&&!draft.name.trim()) {toast('请填写正确名称，或选择“无法确认身份”',true);$('#hero-name').focus();return;}
  busy=true;saveStatus();$('#review-fields').disabled=true;
  try {
    const adding=selectedId==='new';
    const result=await request(adding?'/api/add':'/api/review',{...draft,id:selectedId,frame_id:frameId});
    state=result;temporary=null;dirty=false;loadDraft(result.saved_id);renderAll();updateURL();
    toast(adding?'漏检目标已补入，并保存到本机':'本框修改已保存到本机');
  } catch(error) {toast(error.message,true);}
  finally {busy=false;saveStatus();renderInspector();}
}
function point(event) {
  const inverse=$('#overlay').getScreenCTM()?.inverse();if(!inverse) return null;
  const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(inverse),f=frames.get(frameId);
  return [Math.max(0,Math.min(f.width,Math.round(p.x))),Math.max(0,Math.min(f.height,Math.round(p.y)))];
}
function beginPointer(event) {
  if(event.button!==0||busy||!imageReady) return;
  const p=point(event);if(!p) return;
  if(drawing) {
    event.preventDefault();gesture={type:'draw',start:p,box:[...p,...p]};
  } else {
    const target=event.target.closest('[data-id]');if(!target) return;
    const rid=target.dataset.id;
    if(rid!==selectedId) {if(!canLeave()) return;pickRecord(rid,true);}
    if(!draft||!validBox(draft.xyxy)) return;
    event.preventDefault();gesture={type:event.target.dataset.handle||'move',start:p,original:[...draft.xyxy],moved:false};
  }
  $('#overlay').setPointerCapture(event.pointerId);
}
function movePointer(event) {
  if(!gesture) return;const p=point(event);if(!p) return;
  const f=frames.get(frameId),[sx,sy]=gesture.start;
  if(gesture.type==='draw') {
    gesture.box=[Math.min(sx,p[0]),Math.min(sy,p[1]),Math.max(sx,p[0]),Math.max(sy,p[1])];renderStage();return;
  }
  let box=[...gesture.original],dx=p[0]-sx,dy=p[1]-sy;
  if(gesture.type==='move') {
    dx=Math.max(-box[0],Math.min(f.width-box[2],dx));dy=Math.max(-box[1],Math.min(f.height-box[3],dy));
    box=[box[0]+dx,box[1]+dy,box[2]+dx,box[3]+dy];
  } else {
    if(gesture.type.includes('w')) box[0]=Math.min(box[2]-2,p[0]);
    if(gesture.type.includes('e')) box[2]=Math.max(box[0]+2,p[0]);
    if(gesture.type.includes('n')) box[1]=Math.min(box[3]-2,p[1]);
    if(gesture.type.includes('s')) box[3]=Math.max(box[1]+2,p[1]);
  }
  if(!validBox(box)||box.every((n,i)=>n===draft.xyxy[i])) return;
  draft.xyxy=box;draft.box_approved=false;gesture.moved=true;
  writeBoxInputs();renderStage();drawCrop();setDirty();
}
function endPointer(event) {
  if(!gesture) return;
  const completed=gesture;gesture=null;
  if($('#overlay').hasPointerCapture(event.pointerId)) $('#overlay').releasePointerCapture(event.pointerId);
  if(completed.type==='draw') {
    const [x1,y1,x2,y2]=completed.box;
    if(x2-x1<5||y2-y1<5) {renderStage();toast('请拖出一个有实际宽高的框');return;}
    const number=Math.max(0,...frameRecords(frameId).map(r=>r.number))+1;
    temporary={id:'new',manual:true,frame_id:frameId,capture,number,xyxy:completed.box,hero_name:'unknown',candidate_name:'',accepted:false};
    drawing=false;loadDraft('new');setDirty();$('#record-filter').value='all';renderAll();$('#hero-name').focus();
  } else renderStage();
}
async function resetRecord() {
  if(!selectedId||busy) return;
  if(selectedId==='new') {temporary=null;loadDraft(frameRecords(frameId)[0]?.id||null);renderAll();return;}
  const old=getRecord(selectedId);
  if(!window.confirm(old.manual?'移除这个人工补画目标？':'撤销这个框的名字、坐标和备注修改，恢复原始预测？')) return;
  busy=true;saveStatus();
  try {
    state=await request('/api/reset',{id:selectedId});dirty=false;
    loadDraft(old.manual?frameRecords(frameId)[0]?.id||null:old.id);renderAll();updateURL();toast('已恢复；历史修改记录仍保存在本机');
  } catch(error) {toast(error.message,true);}
  finally {busy=false;saveStatus();renderInspector();}
}
async function toggleComplete() {
  const control=$('#frame-complete');
  if(dirty||busy) {control.checked=!!state.frames[frameId]?.completeness_checked;toast('请先保存当前目标，再记录整图检查');return;}
  busy=true;saveStatus();
  try {
    state=await request('/api/frame',{frame_id:frameId,value:{completeness_checked:control.checked,note:state.frames[frameId]?.note||''}});
    renderHeader();renderFrames();renderFrame();toast('整图漏检检查已保存；未改变逐框身份确认');
  } catch(error) {control.checked=!!state.frames[frameId]?.completeness_checked;toast(error.message,true);}
  finally {busy=false;saveStatus();}
}
async function importBackup(file) {
  if(!file) return;
  if(file.size>20*1024*1024) {toast('备份文件超过20MB，请检查选择的文件',true);return;}
  try {
    const backup=JSON.parse(await file.text());
    if(!window.confirm('将合并备份中的纠错记录；同一个框以导入内容为准。继续导入？')) return;
    busy=true;saveStatus();state=await request('/api/import',{backup});temporary=null;dirty=false;
    if(!getRecord(selectedId)) selectedId=frameRecords(frameId)[0]?.id||null;
    loadDraft(selectedId);renderAll();toast('备份已合并并保存到本机');
  } catch(error) {toast('导入失败：'+error.message,true);}
  finally {busy=false;saveStatus();$('#import-file').value='';renderInspector();}
}
function bind() {
  $('#source-image').addEventListener('load',()=>{imageReady=true;$('#loading-image').hidden=true;drawCrop();});
  $('#source-image').addEventListener('error',()=>{imageReady=false;$('#loading-image').textContent='截图读取失败，请重新载入';$('#loading-image').hidden=false;toast('截图无法读取，请检查原结果目录是否仍在',true);});
  $('#capture-tabs').addEventListener('click',event=>{
    const button=event.target.closest('[data-capture]');if(!button||button.dataset.capture===capture) return;
    const next=data.frames.find(f=>f.capture===button.dataset.capture);pickFrame(next.id);
  });
  $('#frame-search').addEventListener('input',renderFrames);$('#frame-filter').addEventListener('change',renderFrames);
  $('#record-filter').addEventListener('change',renderRecords);
  $('#show-boxes').addEventListener('change',renderStage);
  $('#prev-frame').addEventListener('click',()=>moveFrame(-1));$('#next-frame').addEventListener('click',()=>moveFrame(1));
  $('#next-pending').addEventListener('click',()=>{
    const all=data.frames.flatMap(f=>frameRecords(f.id)),index=all.findIndex(r=>r.id===selectedId);
    const next=[...all.slice(index+1),...all.slice(0,index+1)].find(r=>isPending(r.id)&&r.id!==selectedId);
    if(next) {$('#frame-search').value='';$('#frame-filter').value='all';$('#record-filter').value='all';pickFrame(next.frame_id,next.id);}
    else toast('没有其他未处理目标，可继续核实身份待定项');
  });
  $('#draw-mode').addEventListener('click',()=>{
    if(drawing) {drawing=false;renderFrame();return;}
    if(!canLeave()) return;
    temporary=null;loadDraft(selectedId==='new'?frameRecords(frameId)[0]?.id||null:selectedId);
    drawing=true;$('#show-boxes').checked=true;renderAll();toast('请在原图中拖出漏检英雄的边界');
  });
  const overlay=$('#overlay');overlay.addEventListener('pointerdown',beginPointer);
  overlay.addEventListener('pointermove',movePointer);overlay.addEventListener('pointerup',endPointer);
  overlay.addEventListener('pointercancel',event=>{
    if(gesture?.original&&draft) {draft.xyxy=[...gesture.original];writeBoxInputs();drawCrop();}
    gesture=null;renderStage();
  });
  overlay.addEventListener('keydown',event=>{if(['Enter',' '].includes(event.key)&&event.target.dataset.id){event.preventDefault();pickRecord(event.target.dataset.id);}});
  $('#decision').addEventListener('change',()=>{
    draft.status=$('#decision').value;
    if(draft.status==='excluded') draft.box_approved=false;
    decisionFields();setDirty();
  });
  $('#hero-name').addEventListener('input',()=>{draft.name=$('#hero-name').value;setDirty();});
  $('#note').addEventListener('input',()=>{draft.note=$('#note').value;setDirty();});
  $('#exclusion-reason').addEventListener('change',()=>{draft.exclusion_reason=$('#exclusion-reason').value;setDirty();});
  $('#box-approved').addEventListener('change',()=>{draft.box_approved=$('#box-approved').checked;setDirty();});
  for(const key of ['x1','y1','x2','y2']) $('#'+key).addEventListener('input',()=>{
    draft.xyxy=['x1','y1','x2','y2'].map(k=>$('#'+k).value===''?NaN:Number($('#'+k).value));
    draft.box_approved=false;$('#box-approved').checked=false;setDirty();renderStage();drawCrop();
  });
  $('#reset-box').addEventListener('click',()=>{
    draft.xyxy=[...getRecord(selectedId).xyxy];draft.box_approved=false;writeBoxInputs();renderStage();drawCrop();setDirty();
  });
  $('#use-candidate').addEventListener('click',()=>{
    draft.name=getRecord(selectedId).candidate_name;$('#hero-name').value=draft.name;setDirty();
  });
  $('#review-form').addEventListener('submit',event=>{event.preventDefault();saveRecord();});
  $('#confirm-original').addEventListener('click',()=>saveRecord(true));$('#reset-record').addEventListener('click',resetRecord);
  $('#frame-complete').addEventListener('change',toggleComplete);
  $('#reload').addEventListener('click',async()=>{
    if(!canLeave()) return;
    try {
      const response=await fetch('/api/state');if(!response.ok) throw new Error('无法读取进度');state=await response.json();temporary=null;
      loadDraft(getRecord(selectedId)?selectedId:frameRecords(frameId)[0]?.id||null);renderAll();toast('已载入本机最新记录');
    } catch(error) {toast(error.message,true);}
  });
  $('#import').addEventListener('click',()=>{if(canLeave()) $('#import-file').click();});
  $('#import-file').addEventListener('change',()=>importBackup($('#import-file').files[0]));
  for(const key of ['export-json','export-csv']) $('#'+key).addEventListener('click',event=>{
    if(dirty||busy) {event.preventDefault();toast('请先保存当前修改，再导出已保存的记录');}
  });
  document.addEventListener('keydown',event=>{
    if(event.defaultPrevented||!data) return;
    if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='s') {event.preventDefault();saveRecord();return;}
    if(event.key==='Escape') {drawing=false;gesture=null;renderFrame();return;}
    if(event.target.closest('input,textarea,select,button,a')) return;
    if(event.key==='ArrowRight') {event.preventDefault();moveFrame(1);}
    if(event.key==='ArrowLeft') {event.preventDefault();moveFrame(-1);}
    if(event.key.toLowerCase()==='j') moveRecord(1);
    if(event.key.toLowerCase()==='k') moveRecord(-1);
    if(event.key.toLowerCase()==='a'&&getRecord(selectedId)?.accepted) saveRecord(true);
  });
  window.addEventListener('beforeunload',event=>{if(dirty||busy){event.preventDefault();event.returnValue='';}});
}
async function boot() {
  try {
    const response=await fetch('/api/data');if(!response.ok) throw new Error('数据载入失败');data=await response.json();state=data.state;
    frames=new Map(data.frames.map(f=>[f.id,f]));records=new Map(data.records.map(r=>[r.id,r]));
    const options=$('#hero-options');for(const name of data.catalog) {const option=el('option');option.value=name;options.append(option);}
    const params=new URLSearchParams(location.search);
    const f=data.frames.find(f=>f.capture===params.get('capture')&&f.name===params.get('frame'))||data.frames[0];
    bind();capture=f.capture;frameId=f.id;
    const wanted=frameRecords(f.id).find(r=>String(r.number)===params.get('record'));
    loadDraft(wanted?.id||f.record_ids[0]||null);renderAll();updateURL();$('#workspace').setAttribute('aria-busy','false');
  } catch(error) {
    $('#fatal').hidden=false;$('#fatal').textContent='纠错台暂时无法载入。\n'+error.message+'\n请使用“打开第11和12次交互纠错.bat”重新打开。';
    $('#save-status').textContent='载入失败';$('#save-status').className='error';
  }
}
boot();
