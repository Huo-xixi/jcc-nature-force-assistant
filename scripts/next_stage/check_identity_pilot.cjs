/* Offline report acceptance; reads experiment artifacts and never changes labels. */
const {chromium}=require('@playwright/test');
const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]||'artifacts/identity_pilot_20261117_v1');
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 const page=await browser.newPage({viewport:{width:1440,height:1000}});
 const result={passed:false,checks:[],errors:[]};
 page.on('pageerror',e=>result.errors.push(e.message));
 try{
  const expected=JSON.parse(fs.readFileSync(path.join(out,'evaluation_predictions.json'),'utf8'));
  await page.goto(pathToFileURL(path.join(out,'实验结果.html')).href);
  await page.locator('article img').evaluateAll(images=>images.forEach(im=>im.loading='eager'));
  await page.waitForFunction(()=>[...document.images].every(im=>im.complete&&im.naturalWidth>0));
  if(await page.locator('article').count()!==expected.length)throw Error('Wrong evaluation sample count');
  result.checks.push('All real images load and evaluation counts match JSON');
  fs.mkdirSync(path.join(out,'screenshots'),{recursive:true});
  await page.screenshot({path:path.join(out,'screenshots/01_数据统计与实验结果.png')});
  await page.locator('#filter').selectOption('accepted');
  if(await page.locator('article:visible').count()!==expected.filter(r=>r.accepted).length)throw Error('Accepted filter failed');
  await page.locator('#filter').selectOption('unknown');
  if(await page.locator('article:visible').count()!==expected.filter(r=>!r.accepted).length)throw Error('Unknown filter failed');
  result.checks.push('Accepted and unknown filters agree with actual model predictions');
  await page.locator('#filter').selectOption('all');
  await page.locator('#search').fill('塔里克');
  if(await page.locator('article:visible').count()!==expected.filter(r=>r.true_name.includes('塔里克')).length)throw Error('Name filter failed');
  await page.locator('#search').fill('');
  await page.locator('#search').scrollIntoViewIfNeeded();
  await page.screenshot({path:path.join(out,'screenshots/02_真实裁剪身份预测.png')});
  result.checks.push('Hero filter works; report screenshots saved');
  if(result.errors.length)throw Error(result.errors.join('; '));
  result.passed=true;
 }catch(e){result.failure=e.stack;process.exitCode=1}
 finally{fs.writeFileSync(path.join(out,'browser_acceptance.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));await browser.close()}
})();
