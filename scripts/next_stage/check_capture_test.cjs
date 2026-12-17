/* Verify the real new-capture report without approving any predicted identities. */
const {chromium}=require('@playwright/test');
const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]||'artifacts/capture8_test_20261117_v1');
(async()=>{
 const expected=JSON.parse(fs.readFileSync(path.join(out,'results.json'),'utf8'));
 const result={passed:false,checks:[],errors:[]};
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 const page=await browser.newPage({viewport:{width:1550,height:1080}});
 page.on('pageerror',e=>result.errors.push(e.message));
 try{
  for(const f of expected.frames){
   for(const name of [f.preview,f.original,...f.records.map(r=>r.crop)])if(!fs.existsSync(path.join(out,name)))throw Error('Missing result image: '+name);
   if(f.records.length!==f.count||f.records.filter(r=>r.accepted).length!==f.accepted)throw Error('Inconsistent frame counts');
  }
  result.checks.push('Every frame, preview and crop exists; record totals are consistent');
  await page.goto(pathToFileURL(path.join(out,(expected.summary.capture_label||'第八次采集')+'测试.html')).href);
  if(await page.locator('#frames button').count()!==expected.frames.length)throw Error('Frame list incomplete');
  fs.mkdirSync(path.join(out,'screenshots'),{recursive:true});
  for(const i of [0,Math.floor(expected.frames.length/2),expected.frames.length-1]){
   await page.locator(`#frames button[data-index="${i}"]`).click();
   await page.waitForFunction(()=>[...document.querySelectorAll('#preview,#gallery img')].every(im=>im.complete&&im.naturalWidth>0));
   if(await page.locator('#gallery article').count()!==expected.frames[i].count)throw Error('Crop gallery mismatch');
   await page.screenshot({path:path.join(out,`screenshots/frame_${i+1}.png`)});
  }
  result.checks.push('First, middle and last real screenshots render with matching crops');
  const last=expected.frames.at(-1);
  await page.locator('#crop-filter').selectOption('accepted');
  if(await page.locator('#gallery article').count()!==last.accepted)throw Error('Named filter failed');
  await page.locator('#crop-filter').selectOption('unknown');
  if(await page.locator('#gallery article').count()!==last.count-last.accepted)throw Error('Unknown filter failed');
  await page.locator('#crop-filter').selectOption('all');
  const src=await page.locator('#preview').getAttribute('src');
  await page.locator('#toggle').click();
  if(await page.locator('#preview').getAttribute('src')===src)throw Error('Original view failed');
  await page.locator('#preview').click();
  if(!await page.locator('#zoom').evaluate(el=>el.open))throw Error('Zoom failed');
  await page.locator('#close').click();
  await page.locator('#frame-filter').selectOption('named');
  if(await page.locator('#frames button').count()!==expected.frames.filter(f=>f.accepted>0).length)throw Error('Named-frame filter failed');
  result.checks.push('Name/unknown filters, original view and zoom work');
  if(result.errors.length)throw Error(result.errors.join('; '));
  result.passed=true;
 }catch(e){result.failure=e.stack;process.exitCode=1}
 finally{fs.writeFileSync(path.join(out,'browser_acceptance.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));await browser.close()}
})();
