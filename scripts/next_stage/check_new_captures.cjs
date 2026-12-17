/* Verify new-capture reports and two actual uploads without changing labels. */
const {chromium}=require('@playwright/test');
const fs=require('fs'),path=require('path');
const root=path.resolve(process.argv[2]);
const result={passed:false,checks:[],runs:[],errors:[]};
const local='http://127.0.0.1:8769';
const artifact='/artifacts/'+path.relative(path.resolve('artifacts'),root).replaceAll('\\','/');
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 const page=await browser.newPage({viewport:{width:1550,height:1080}});
 page.on('pageerror',e=>result.errors.push(e.message));
 fs.mkdirSync(path.join(root,'screenshots'),{recursive:true});
 try{
  await page.goto(local+artifact+'/index.html');
  if(await page.locator('table tr').count()!==3)throw Error('Summary table missing batches');
  await page.screenshot({path:path.join(root,'screenshots','数据统计与入口.png'),fullPage:true});
  for(const cap of [9,10]){
   const dir=path.join(root,'capture'+cap);
   const data=JSON.parse(fs.readFileSync(path.join(dir,'results.json'),'utf8'));
   if(data.summary.model_version!=='identity_optimized_20261117_v5')throw Error('Unexpected model');
   if(data.summary.training_performed||data.summary.thresholds_changed)throw Error('Frozen protocol broken');
   let total=0,accepted=0;
   for(const f of data.frames){
    if(f.records.length!==f.count||f.records.filter(r=>r.accepted).length!==f.accepted)throw Error('Frame count mismatch');
    total+=f.count;accepted+=f.accepted;
    for(const file of [f.original,f.preview,...f.records.map(r=>r.crop)])if(!fs.existsSync(path.join(dir,file)))throw Error('Missing image '+file);
   }
   if(total!==data.summary.detections||accepted!==data.summary.accepted)throw Error('Totals mismatch');
   const report=local+artifact+'/capture'+cap+'/'+encodeURIComponent(data.summary.capture_label+'测试.html');
   await page.goto(report);
   if(!await page.locator('header').textContent().then(t=>t.includes('28')&&t.includes('0.85')))throw Error('Stale model description');
   if(await page.locator('#frames button').count()!==data.frames.length)throw Error('Frame list incomplete');
   for(const i of [0,Math.floor(data.frames.length/2),data.frames.length-1]){
    await page.locator(`#frames button[data-index="${i}"]`).click();
    await page.waitForFunction(()=>[...document.querySelectorAll('#preview,#gallery img')].every(im=>im.complete&&im.naturalWidth>0));
    if(await page.locator('#gallery article').count()!==data.frames[i].count)throw Error('Crop gallery mismatch');
    await page.screenshot({path:path.join(root,'screenshots',`capture${cap}_frame_${i+1}.png`)});
   }
   const f=data.frames.at(-1);
   await page.locator('#crop-filter').selectOption('accepted');
   if(await page.locator('#gallery article').count()!==f.accepted)throw Error('Name filter failed');
   await page.locator('#crop-filter').selectOption('unknown');
   if(await page.locator('#gallery article').count()!==f.count-f.accepted)throw Error('Unknown filter failed');
   await page.locator('#toggle').click();await page.locator('#preview').click();
   if(!await page.locator('#zoom').evaluate(e=>e.open))throw Error('Zoom failed');
   await page.locator('#close').click();
   result.checks.push(`capture${cap}: every crop exists, totals match, first/middle/last frames render, filters and zoom work`);
   // Deterministic middle frame, fresh YOLO and identity execution.
   const middle=Math.floor(data.frames.length/2);
   const sample=data.frames.slice(middle).find(f=>f.count>0)||data.frames.find(f=>f.count>0)||data.frames[0];
   await page.goto(local+'/');
   await page.waitForFunction(()=>document.querySelector('#model').textContent.includes('28'));
   await page.locator('#file').setInputFiles(sample.source);
   const responsePromise=page.waitForResponse(r=>r.url().endsWith('/api/detect')&&r.request().method()==='POST',{timeout:180000});
   await page.locator('#run').click();const response=await responsePromise;const actual=await response.json();
   if(!response.ok())throw Error(JSON.stringify(actual));
   await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('完成'));
   if(actual.count!==sample.count||actual.accepted!==sample.accepted)throw Error('Fresh inference differs from batch');
   actual.records.forEach((a,i)=>{const b=sample.records[i];if(a.id===''||JSON.stringify(a.xyxy)!==JSON.stringify(b.xyxy)||a.hero_name!==b.hero_name||Math.abs(a.score-b.score)>1e-5)throw Error('Fresh record mismatch');});
   await page.waitForFunction(()=>[...document.querySelectorAll('#preview,#gallery img')].every(im=>im.complete&&im.naturalWidth>0));
   await page.screenshot({path:path.join(root,'screenshots',`capture${cap}_真实上传.png`)});
   result.runs.push({capture:cap,frame:sample.name,detections:actual.count,accepted:actual.accepted,fresh_predictions_match:true});
  }
  if(result.errors.length)throw Error(result.errors.join('; '));
  result.checks.push('Two fresh uploads reproduce the saved YOLO boxes and identity decisions');
  result.passed=true;
 }catch(e){result.failure=e.stack;process.exitCode=1;}
 finally{fs.writeFileSync(path.join(root,'browser_acceptance.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));await browser.close();}
})();
