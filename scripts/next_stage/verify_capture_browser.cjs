/* Check the generated offline gallery against the saved inference records. */
const { chromium } = require('@playwright/test');
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');
const assert = require('node:assert/strict');
const directory=path.resolve(process.argv[2]);
const read=p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,''));
(async()=>{
  const report={passed:false,offline:true,errors:[],frames:[],screenshots_are_actual_browser_renders:true};
  const browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1500,height:1000},deviceScaleFactor:1});
  const imagesReady=async()=>{await page.waitForFunction(()=>[...document.images].every(im=>im.complete&&im.naturalWidth>0));};
  page.on('pageerror',e=>report.errors.push(e.message));
  page.on('requestfailed',r=>report.errors.push(r.url()+': '+r.failure().errorText));
  fs.mkdirSync(path.join(directory,'screenshots'),{recursive:true});
  try{
    await page.goto(pathToFileURL(path.join(directory,'index.html')).href);
    await imagesReady();assert.equal(await page.locator('tbody tr').count(),2);
    for(const href of await page.locator('a').evaluateAll(items=>items.map(a=>a.getAttribute('href')))){
      assert.ok(fs.existsSync(path.resolve(directory,decodeURIComponent(href))),`Broken summary link: ${href}`);
    }
    await page.screenshot({path:path.join(directory,'screenshots/汇总页面.png'),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),'Summary mobile horizontal overflow');
    await page.setViewportSize({width:1500,height:1000});
    const summary=read(path.join(directory,'summary.json'));
    for(const capture of summary.captures){
      const group=capture.capture_group;
      const payload=read(path.join(directory,'frozen',group,'results.json'));
      await page.goto(pathToFileURL(path.join(directory,group+'.html')).href);
      assert.equal(await page.locator('#frames button').count(),payload.frames.length);
      for(const index of [0,Math.floor(payload.frames.length/2),payload.frames.length-1]){
        await page.locator('#frames button').nth(index).click();
        assert.ok((await page.locator('#frame-title').textContent()).startsWith(payload.frames[index].name));
        await page.selectOption('#filter','all');await imagesReady();
        assert.equal(await page.locator('#cards article').count(),payload.frames[index].records.length);
        for(const mode of ['strict','baseline','candidate']){
          await page.selectOption('#mode',mode);
          const expected=payload.frames[index].records.filter(r=>mode==='strict'?r.accepted&&r.score>=.88:mode==='baseline'?r.accepted:r.score>=.65&&r.candidate_name).length;
          await page.selectOption('#filter','named');await imagesReady();
          assert.equal(await page.locator('#cards article').count(),expected);
          await page.selectOption('#filter','unknown');await imagesReady();
          assert.equal(await page.locator('#cards article').count(),payload.frames[index].records.length-expected);
        }
        report.frames.push({group,frame:payload.frames[index].name,filters_passed:true});
      }
      await page.selectOption('#filter','all');await page.selectOption('#mode','strict');
      await page.locator('#frames button').nth(Math.floor(payload.frames.length/2)).click();await imagesReady();
      await page.screenshot({path:path.join(directory,'screenshots',group+'_逐帧页面.png'),fullPage:true});
      const fragment=payload.frames[2].name;
      await page.fill('#search',fragment);assert.equal(await page.locator('#frames button:visible').count(),1);
      await page.fill('#search','');
      await page.setViewportSize({width:390,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),'Mobile horizontal overflow');
      await page.screenshot({path:path.join(directory,'screenshots',group+'_手机布局.png'),fullPage:true});
      await page.setViewportSize({width:1500,height:1000});
    }
    assert.deepEqual(report.errors,[]);report.passed=true;
  }catch(error){report.failure=error.stack;process.exitCode=1;}
  finally{fs.writeFileSync(path.join(directory,'browser_acceptance.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));await browser.close();}
})();
