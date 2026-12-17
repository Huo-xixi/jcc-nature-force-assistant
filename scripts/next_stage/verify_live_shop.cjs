const {chromium}=require('@playwright/test');
const fs=require('fs');
(async()=>{
 const report=JSON.parse(fs.readFileSync('artifacts/mumu_live_20261202/offline_verification.json','utf8'));
 const result=report.results.at(-1);
 const expected=['奥恩','卡尔玛','慎','沃里克','雷克塞'];
 if(JSON.stringify(result.shop.results.map(r=>r.hero_name))!==JSON.stringify(expected))throw Error('Archived shop recognition mismatch');
 const browser=await chromium.launch({headless:true,channel:'msedge'});
 try{
 const page=await browser.newPage({viewport:{width:1440,height:1100}});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.route('**/api/state',route=>route.fulfill({json:{ready:true,enabled:true,stale:false,sequence:1,result,profile:JSON.parse(fs.readFileSync('vision/live/profile.json','utf8'))}}));
 await page.route('**/frame.jpg*',route=>route.fulfill({path:report.source,contentType:'image/png'}));
 await page.goto('http://127.0.0.1:8783/');
 await page.waitForFunction(()=>document.querySelector('#shop').textContent.includes('雷克塞'));
 if(await page.locator('#shop > div').count()!==5)throw Error('Expected five shop slots');
 await page.screenshot({path:'artifacts/mumu_live_20261202/shop_viewer.png',fullPage:true});
 const cleared=await page.evaluate(()=>{renderShop({status:'ok',results:[]});return document.querySelector('#shop').textContent});
 if(cleared.includes('奥恩')||!cleared.includes('未知 / 空位'))throw Error('Old shop names retained');
 if(errors.length)throw Error(errors.join('\n'));
 console.log(JSON.stringify({archivedShopFiveNamesMatch:true,fiveSlotsRendered:true,oldNamesCleared:true,pageErrors:errors}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
