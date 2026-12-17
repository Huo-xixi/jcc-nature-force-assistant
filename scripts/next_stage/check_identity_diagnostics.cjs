/* Verify the actual saved-run diagnosis in an installed Chrome; no new inference. */
const {chromium}=require('@playwright/test');
const fs=require('fs');
const path=require('path');
const root=path.resolve(__dirname,'../..');
const base='http://127.0.0.1:8767';
(async()=>{
  const browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1500,height:1000}});
  const report={passed:false,checks:[],errors:[],new_inference_started:false};
  let target;
  page.on('pageerror',e=>report.errors.push(e.message));
  try {
    const response=await page.request.get(base+'/api/state');
    if(response.status()!==200)throw Error('Service unavailable');
    const state=await response.json();
    const run=state.runs.find(r=>r.run_id==='20261116T151249Z_48e20874');
    if(!run?.identity_diagnostics_url)throw Error('Saved-run diagnostic link missing');
    target=path.resolve(root,'artifacts/auto_identity_20261115',
      decodeURIComponent(run.identity_diagnostics_url).replace(/^\/files\//,''),'..');
    report.run_id=run.run_id;
    report.diagnostics_url=base+run.identity_diagnostics_url;
    await page.goto(base+'/');
    await page.waitForFunction(()=>document.getElementById('message').textContent.includes('服务已连接'));
    await page.selectOption('#run',run.run_id);
    const link=page.locator('#identity-diagnostics');
    if(!await link.isVisible()||await link.getAttribute('href')!==run.identity_diagnostics_url)
      throw Error('Diagnostic link not visible for selected run');
    if(await page.locator('#board-gallery .tile').count()!==7)throw Error('Original gallery changed');
    report.checks.push('Selected original run retains seven detections and exposes diagnosis');
    await link.click();
    await page.waitForURL(base+run.identity_diagnostics_url);
    await page.waitForFunction(()=>[...document.images].every(im=>im.complete&&im.naturalWidth>0));
    if(await page.locator('article').count()!==7)throw Error('Not all seven inputs displayed');
    if(await page.locator('img[alt="实际输入RGB"]').count()!==21)throw Error('Expected three views per target');
    if(await page.locator('img[alt="游戏内名称"]').count()!==5)throw Error('Shop text crops missing');
    report.checks.push('Seven targets, 21 RGB inputs and five source text crops load');
    for(const file of ['diagnosis.json','mapping_audit.json']){
      const url=new URL(file,report.diagnostics_url).href;
      if((await page.request.get(url)).status()!==200)throw Error('Missing '+file);
    }
    report.checks.push('Diagnostic data and mapping audit downloads return HTTP 200');
    await page.screenshot({path:path.join(target,'诊断页面_真实运行.png'),fullPage:true});
    await page.locator('article').first().screenshot({path:path.join(target,'棋子实际输入_示例.png')});
    if(report.errors.length)throw Error(report.errors.join('; '));
    report.passed=true;
  }catch(e){report.failure=e.stack;process.exitCode=1}
  finally{
    if(target)fs.writeFileSync(path.join(target,'browser_acceptance.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify(report,null,2));
    await browser.close();
  }
})();
