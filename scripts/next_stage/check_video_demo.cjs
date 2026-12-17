const {chromium}=require('@playwright/test');
const fs=require('fs');
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 const page=await browser.newPage({viewport:{width:1450,height:1100}});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 try{
  await page.goto('http://127.0.0.1:8773/');
  await page.waitForFunction(()=>document.querySelector('#summary').textContent.includes('采样 211 帧'));
  await page.waitForFunction(()=>document.querySelector('video').readyState>=2);
  const range=await page.request.get('http://127.0.0.1:8773/video',{headers:{Range:'bytes=0-31'}});
  if(range.status()!==206||(await range.body()).length!==32)throw Error('Range request failed');
  await page.locator('#next').click();
  await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('采样 2/211'));
  await page.waitForFunction(()=>Math.abs(document.querySelector('video').currentTime-8)<.1);
  await page.locator('#previous').click();
  await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('采样 1/211'));
  await page.evaluate(async()=>{const d=await fetch('/results.json').then(r=>r.json());document.querySelector('video').currentTime=d.frames[100].time});
  await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('采样 101/211'));
  await page.waitForFunction(()=>!document.querySelector('video').seeking);
  await page.screenshot({path:'artifacts/video11_20261130/viewer.png',fullPage:true});
  await page.locator('#speed').selectOption('2');
  if(await page.locator('video').evaluate(v=>v.playbackRate)!==2)throw Error('Speed failed');
  await page.locator('video').evaluate(v=>v.play());
  await page.waitForFunction(()=>document.querySelector('video').currentTime>800.3);
  await page.locator('video').evaluate(v=>v.pause());
  if(errors.length)throw Error(errors.join(';'));
  const result={passed:true,checks:['211 samples loaded','MP4 decoded','HTTP range 206','next/previous sample synchronization','seek to 800 seconds','speed and playback'],errors};
  fs.writeFileSync('artifacts/video11_20261130/browser_acceptance.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
