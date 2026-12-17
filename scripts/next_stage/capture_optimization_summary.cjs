const {chromium}=require('@playwright/test');
const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url');
(async()=>{
const root=path.resolve('artifacts/identity_optimized_20261117_v5');
const browser=await chromium.launch({headless:true,channel:'chrome'});
const page=await browser.newPage({viewport:{width:1500,height:1080}});
await page.goto(pathToFileURL(path.join(root,'优化结果总览.html')).href);
if(!await page.locator('body').textContent().then(t=>t.includes('21.36%')&&t.includes('14.69%')))throw Error('Summary values incorrect');
await page.screenshot({path:path.join(root,'screenshots','优化结果总览.png'),fullPage:true});
await page.goto('http://127.0.0.1:8769/');
await page.waitForFunction(()=>document.querySelectorAll('#links a').length===2);
await page.screenshot({path:path.join(root,'screenshots','演示程序首页.png'),fullPage:true});
await browser.close();console.log('Saved real summary and running demo screenshots');
})();
