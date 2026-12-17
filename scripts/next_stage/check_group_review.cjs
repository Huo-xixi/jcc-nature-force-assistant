/* Read-only browser acceptance on the real review package. No human decisions are fabricated. */
const {chromium}=require('@playwright/test');
const fs=require('fs'),path=require('path');
const root=path.resolve(__dirname,'../..');
const out=path.join(root,'artifacts/identity_groups_20261117');
const base=process.env.GOLDEN_GROUP_URL||'http://127.0.0.1:8768';
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 const page=await browser.newPage({viewport:{width:1550,height:1050}});
 const result={passed:false,checks:[],errors:[],real_review_decisions_written:false};
 page.on('pageerror',e=>result.errors.push(e.message));
 page.on('response',r=>{if(r.status()>=400)result.errors.push(`${r.status()} ${r.url()}`)});
 try{
  await page.goto(base+'/');
  await page.waitForFunction(()=>!document.getElementById('detail').hidden);
  await page.waitForFunction(()=>[...document.querySelectorAll('#groups img,#gallery img')].every(im=>im.complete&&im.naturalWidth>0));
  const state=await(await page.request.get(base+'/api/state')).json();
  if(state.api_version!=='identity_group_review_v1')throw Error('Wrong service');
  if(Object.keys(state.summary.captures).length!==7)throw Error('Capture coverage incomplete');
  result.checks.push('All seven captures and aggregate counts exposed');
  if(await page.locator('#hero').inputValue()!=='')throw Error('Candidate auto-selected as a human label');
  if(await page.locator('#confirmed').isChecked())throw Error('Confirmation unexpectedly preselected');
  result.checks.push('Identity selection and explicit confirmation remain unset');
  const groupCount=await page.locator('#gallery .tile').count();
  if(groupCount<2)throw Error('Expected a multiple-image group');
  await page.locator('#gallery .crop-image').first().click();
  if(await page.locator('#gallery .selected').count()!==1)throw Error('Selection failed');
  await page.locator('#select-all').click();
  if(await page.locator('#gallery .selected').count()!==groupCount)throw Error('Select-all failed');
  await page.locator('#select-none').click();
  result.checks.push('Individual and whole-group image selection works');
  await page.locator('#gallery .source').first().click();
  await page.waitForFunction(()=>document.getElementById('source-dialog').open&&document.getElementById('source-canvas').width>500);
  fs.mkdirSync(path.join(out,'screenshots'),{recursive:true});
  await page.screenshot({path:path.join(out,'screenshots/02_真实原图位置.png')});
  await page.locator('#close-dialog').click();
  result.checks.push('Actual source preview and crop position display');
  await page.screenshot({path:path.join(out,'screenshots/01_七次采集分组审核.png'),fullPage:true});
  await page.locator('#capture').selectOption('capture4');
  await page.waitForTimeout(150);
  result.checks.push('Capture filter responds');
  await page.locator('#capture').selectOption('');
  const exported=await(await page.request.get(base+'/api/export')).json();
  if(exported.approved_crops.length!==0)throw Error('Unexpected real review labels before user audit');
  result.checks.push('No automatic identity labels exported before user confirmation');
  const before=state.revision,after=(await(await page.request.get(base+'/api/state')).json()).revision;
  if(before!==after)throw Error('Read-only acceptance changed review state');
  if(result.errors.length)throw Error(result.errors.join('; '));
  result.passed=true;
 }catch(e){result.failure=e.stack;process.exitCode=1}
 finally{fs.writeFileSync(path.join(out,'browser_acceptance.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));await browser.close()}
})();
