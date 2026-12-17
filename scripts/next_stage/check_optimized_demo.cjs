const {chromium}=require('@playwright/test');
const fs=require('fs'),path=require('path');
const root=path.resolve('artifacts/identity_optimized_20261117_v5');
const result={passed:false,checks:[],runs:[],errors:[]};
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 const page=await browser.newPage({viewport:{width:1500,height:1050}});
 page.on('pageerror',e=>result.errors.push(e.message));
 fs.mkdirSync(path.join(root,'screenshots'),{recursive:true});
 try{
  await page.goto('http://127.0.0.1:8769/');
  await page.waitForFunction(()=>document.querySelectorAll('#links a').length===2);
  if(!await page.locator('#model').textContent().then(t=>t.includes('28')))throw Error('Wrong model class count');
  for(const [cap,name] of [[7,'frame_00123.jpg'],[8,'frame_00037.jpg']]){
   const expected=JSON.parse(fs.readFileSync(path.resolve(`artifacts/capture${cap}_optimized_20261117_v5/results.json`),'utf8'));
   const frame=expected.frames.find(f=>f.name===name);if(!frame)throw Error('Missing fixed example');
   await page.locator('#file').setInputFiles(frame.source);
   const responsePromise=page.waitForResponse(r=>r.url().endsWith('/api/detect')&&r.request().method()==='POST',{timeout:180000});
   await page.locator('#run').click();const response=await responsePromise;const data=await response.json();
   if(!response.ok())throw Error(JSON.stringify(data));
   await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('完成'));
   if(data.count!==frame.count||data.accepted!==frame.accepted)throw Error('Fresh YOLO+identity differs from replay');
   for(let i=0;i<data.records.length;i++){
    const a=data.records[i],b=frame.records[i];
    if(JSON.stringify(a.xyxy)!==JSON.stringify(b.xyxy)||a.hero_name!==b.hero_name||Math.abs(a.score-b.score)>1e-5)throw Error('Fresh prediction mismatch');
   }
   if(await page.locator('#gallery article').count()!==frame.count)throw Error('Gallery incomplete');
   await page.waitForFunction(()=>[...document.querySelectorAll('#preview,#gallery img')].every(i=>i.complete&&i.naturalWidth>0));
   await page.screenshot({path:path.join(root,'screenshots',`upload_capture${cap}.png`),fullPage:true});
   result.runs.push({capture:cap,frame:name,count:data.count,accepted:data.accepted,run_id:data.run_id,fresh_predictions_match:true});
  }
  result.checks.push('Two real uploads execute YOLO and three-view identity extraction; predictions match complete replay');
  result.checks.push('All image resources render; model version, result counts and both report links are correct');
  const wrongOrigin=await page.request.post('http://127.0.0.1:8769/api/detect',{headers:{Origin:'http://example.invalid'},data:{image_base64:''}});
  if(wrongOrigin.status()!==403)throw Error('Cross-origin request not rejected');
  result.checks.push('Cross-origin writes rejected');
  if(result.errors.length)throw Error(result.errors.join('; '));result.passed=true;
 }catch(e){result.failure=e.stack;process.exitCode=1}
 finally{fs.writeFileSync(path.join(root,'browser_acceptance.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));await browser.close();}
})();
