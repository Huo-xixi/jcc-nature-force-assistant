/* Exercise real corrections against a disposable store; never write user reviews. */
const {chromium}=require('@playwright/test');
const assert=require('node:assert/strict');
const fs=require('fs');const path=require('path');const os=require('os');
const {spawn}=require('child_process');
const root=path.resolve(__dirname,'../..');
const python='D:\\Anaconda\\envs\\pedestrian-tracking\\python.exe';
const temp=fs.mkdtempSync(path.join(os.tmpdir(),'capture-correction-test-'));
const out=path.join(root,'artifacts/capture_correction_acceptance_20261126');fs.mkdirSync(out,{recursive:true});
const origin='http://127.0.0.1:8792';let server,browser,logs='';
const report={passed:false,checks:[],errors:[],test_reviews_directory:temp,user_review_store_modified:false};
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function start(){
  server=spawn(python,['-u','-m','vision.auto_identity.capture_correction','--port','8792','--review-directory',temp],{cwd:root,windowsHide:true,env:{...process.env,PYTHONIOENCODING:'utf-8'}});
  server.stdout.on('data',v=>logs+=v);server.stderr.on('data',v=>logs+=v);
  for(let i=0;i<120;i++){try{const r=await fetch(origin+'/api/health');if(r.ok)return;}catch{} await pause(250);}
  throw new Error('Test server did not start: '+logs);
}
async function stop(){if(server&&server.exitCode===null){const done=new Promise(r=>server.once('exit',r));server.kill();await done;}server=null;}
async function json(route,body){const r=await fetch(origin+route,body?{method:'POST',headers:{'Content-Type':'application/json','Origin':origin},body:JSON.stringify(body)}:{});return {status:r.status,body:await r.json()};}
async function saved(page,revision){
  for(let i=0;i<80;i++){
    const s=await json('/api/state');
    if(s.body.revision===revision){await page.waitForFunction(()=>!document.querySelector('#save-status').textContent.includes('正在保存')&&!document.querySelector('#save-status').textContent.includes('未保存'));return s.body;}
    await pause(100);
  }
  throw new Error('Expected saved revision '+revision+', got '+JSON.stringify((await json('/api/state')).body));
}
async function ready(page){await page.waitForSelector('#workspace[aria-busy="false"]');await page.waitForFunction(()=>{const i=document.querySelector('#source-image');return i.complete&&i.naturalWidth>0;});}
async function save(page,revision){await page.locator('#save-record').click();return saved(page,revision);}
(async()=>{
 try{
  await start();browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1540,height:1100},acceptDownloads:true});
  page.on('pageerror',e=>report.errors.push(e.message));
  page.on('dialog',dialog=>dialog.accept());
  await page.goto(origin);await ready(page);
  const initial=(await json('/api/data')).body;
  assert.equal(initial.frames.length,293);assert.equal(initial.records.length,3006);assert.equal(initial.state.revision,0);
  assert.equal(await page.locator('#frame-list button').count(),169);report.checks.push('293 frames and 3006 original predictions loaded');
  await page.screenshot({path:path.join(out,'desktop_initial.png'),fullPage:true});

  const original=initial.records.find(r=>r.accepted),frame=initial.frames.find(f=>f.id===original.frame_id);
  await page.goto(`${origin}/?capture=${original.capture}&frame=${frame.name}&record=${original.number}`);await ready(page);
  await page.locator('#confirm-original').click();let state=await saved(page,1);
  assert.equal(state.reviews[original.id].status,'confirmed');assert.equal(state.reviews[original.id].name,original.hero_name);
  assert.equal(state.reviews[original.id].box_approved,false);report.checks.push('Original identity confirmation does not approve box geometry');
  await page.reload();await ready(page);assert.equal(await page.locator('#decision').inputValue(),'hero');
  assert.equal(await page.locator('#hero-name').inputValue(),original.hero_name);report.checks.push('Saved identity survives browser reload');

  await page.locator('#hero-name').fill('测试英雄');await page.locator('#note').fill('测试备注，不写入用户审核记录');
  await page.locator('#x1').fill(String(original.xyxy[0]+1));await page.locator('#box-approved').check();
  state=await save(page,2);assert.equal(state.reviews[original.id].status,'corrected');
  assert.equal(state.reviews[original.id].xyxy[0],original.xyxy[0]+1);assert.equal(state.reviews[original.id].box_approved,true);
  assert.equal(state.reviews[original.id].training_eligible,false);report.checks.push('Name, note, pixel coordinates and explicit box approval persist');

  await page.locator('#decision').selectOption('excluded');await page.locator('#exclusion-reason').selectOption('召唤物');
  state=await save(page,3);assert.equal(state.reviews[original.id].status,'excluded');assert.equal(state.reviews[original.id].box_approved,false);
  assert.equal(state.reviews[original.id].name,'');report.checks.push('Non-hero exclusion clears identity and geometry approval');

  await page.locator('#decision').selectOption('uncertain');state=await save(page,4);assert.equal(state.reviews[original.id].status,'uncertain');
  const bad=await json('/api/review',{revision:4,id:original.id,status:'hero',name:'',xyxy:original.xyxy});assert.equal(bad.status,400);
  const bounds=await json('/api/review',{revision:4,id:original.id,status:'uncertain',xyxy:[-1,0,20,20]});assert.equal(bounds.status,400);
  assert.equal((await json('/api/state')).body.revision,4);report.checks.push('Reject empty identities and invalid coordinates without mutation');

  // A second browser tab submits an obsolete revision.
  const conflict=await json('/api/review',{revision:3,id:original.id,status:'uncertain',xyxy:original.xyxy});assert.equal(conflict.status,409);
  const evil=await fetch(origin+'/api/reset',{method:'POST',headers:{'Content-Type':'application/json','Origin':'https://example.com'},body:JSON.stringify({revision:4,id:original.id})});assert.equal(evil.status,403);
  report.checks.push('Reject stale-tab writes and cross-origin mutations');

  // Pointer movement uses original image coordinates and reopens geometry approval.
  await page.locator('#overlay rect.target.selected').evaluate(node=>node.focus());
  const boxBefore=[...state.reviews[original.id].xyxy];
  const selected=page.locator('#overlay rect.target.selected');const boundsOnPage=await selected.boundingBox();
  await page.mouse.move(boundsOnPage.x+boundsOnPage.width/2,boundsOnPage.y+boundsOnPage.height/2);
  await page.mouse.down();await page.mouse.move(boundsOnPage.x+boundsOnPage.width/2+6,boundsOnPage.y+boundsOnPage.height/2+4,{steps:3});await page.mouse.up();
  assert.notEqual(Number(await page.locator('#x1').inputValue()),boxBefore[0]);
  assert.equal(await page.locator('#box-approved').isChecked(),false);
  state=await save(page,5);report.checks.push('Pointer box movement saves source pixel coordinates');

  await page.locator('#draw-mode').click();const stage=await page.locator('#overlay').boundingBox();
  await page.mouse.move(stage.x+stage.width*.33,stage.y+stage.height*.43);await page.mouse.down();
  await page.mouse.move(stage.x+stage.width*.40,stage.y+stage.height*.61,{steps:4});await page.mouse.up();
  assert.ok((await page.locator('#selected-title').textContent()).includes('补画'));
  await page.locator('#hero-name').fill('蕾欧娜');await page.locator('#box-approved').check();state=await save(page,6);
  const added=Object.entries(state.reviews).find(([,r])=>r.manual);assert.ok(added);assert.equal(added[1].name,'蕾欧娜');
  report.checks.push('Draw and save a missed hero without modifying original detections');
  const corner=page.locator('#overlay [data-handle="se"]');const cb=await corner.boundingBox();const previousX2=added[1].xyxy[2];
  await page.mouse.move(cb.x+cb.width/2,cb.y+cb.height/2);await page.mouse.down();await page.mouse.move(cb.x+cb.width/2+5,cb.y+cb.height/2+5);await page.mouse.up();
  assert.ok(Number(await page.locator('#x2').inputValue())>previousX2);assert.equal(await page.locator('#box-approved').isChecked(),false);
  state=await save(page,7);report.checks.push('Resize handle updates manual box and requires renewed boundary confirmation');

  await page.locator('#frame-complete').check();state=await saved(page,8);assert.equal(state.frames[original.frame_id].completeness_checked,true);
  const exportData=(await json('/api/export/json')).body;assert.equal(exportData.records.length,3007);
  assert.ok(exportData.records.every(r=>r.full_image_human_approved===false&&r.training_eligible===false));
  const downloadPromise=page.waitForEvent('download');await page.locator('#export-json').click();const download=await downloadPromise;
  const backupFile=path.join(temp,'ui-backup.json');await download.saveAs(backupFile);assert.equal(JSON.parse(fs.readFileSync(backupFile)).dataset_id,initial.dataset_id);
  report.checks.push('Frame completeness remains separate; JSON export downloads valid backup');
  const csv=await fetch(origin+'/api/export/csv');assert.equal(csv.status,200);assert.ok((await csv.text()).includes('reviewed_name'));

  await page.locator('#reset-record').click();state=await saved(page,9);assert.ok(!state.reviews[added[0]]);
  await page.locator('#import-file').setInputFiles(backupFile);state=await saved(page,10);assert.equal(state.reviews[added[0]].name,'蕾欧娜');
  report.checks.push('Remove added target, then import backup and restore corrections');

  await page.locator('#record-filter').selectOption('changed');assert.ok(await page.locator('#record-list button').count()>=1);
  await page.locator('#record-filter').selectOption('all');await page.locator('#frame-search').fill('00001');assert.equal(await page.locator('#frame-list button').count(),1);
  await page.locator('#frame-search').fill('');await page.locator('[data-capture="capture12"]').click();await ready(page);
  assert.equal(await page.locator('#frame-list button').count(),124);assert.equal(await page.locator('#record-list button').count(),0);
  await page.locator('#next-pending').click();await ready(page);assert.ok(await page.locator('#record-list button').count()>0);
  report.checks.push('Filters, capture switch, zero-detection frame and next pending navigation');

  // Inspect an actual known confusion frame after returning to a clean target.
  await page.goto(origin+'/?capture=capture12&frame=frame_00037.jpg&record=1');await ready(page);assert.equal(await page.locator('#finding').isVisible(),true);
  await page.screenshot({path:path.join(out,'desktop_review.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});await ready(page);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Mobile horizontal overflow');
  await page.screenshot({path:path.join(out,'mobile_review.png'),fullPage:true});report.checks.push('Known visual findings, 390px layout, no horizontal overflow');
  await page.setViewportSize({width:1540,height:1100});

  await stop();await start();const restarted=(await json('/api/state')).body;
  assert.equal(restarted.revision,10);assert.equal(restarted.reviews[added[0]].name,'蕾欧娜');
  await page.reload();await ready(page);report.checks.push('Corrections and audit history survive server restart');
  const events=fs.readFileSync(path.join(temp,'events.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
  assert.equal(events.length,10);assert.ok(events.every(e=>e.origin==='explicit_user_correction_ui'));
  assert.deepEqual(report.errors,[]);report.passed=true;
 }catch(error){report.failure=error.stack;process.exitCode=1;}
 finally{if(browser)await browser.close();await stop();fs.writeFileSync(path.join(out,'browser_acceptance.json'),JSON.stringify(report,null,2));fs.writeFileSync(path.join(out,'test_server.log'),logs);console.log(JSON.stringify(report));}
})();
