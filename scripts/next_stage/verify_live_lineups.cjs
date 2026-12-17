const {chromium}=require('@playwright/test');
(async()=>{
const browser=await chromium.launch({headless:true,channel:'msedge'});
try{
const page=await browser.newPage({viewport:{width:1440,height:1100}});const errors=[];
page.on('pageerror',e=>errors.push(e.message));
await page.goto('http://127.0.0.1:8783/');
await page.waitForFunction(()=>document.querySelector('#add-champion').options.length>0);
await page.locator('#add-champion').selectOption('2508');
await page.locator('#add-champion-button').click();
await page.waitForFunction(()=>document.querySelectorAll('.lineup-card').length===3);
await page.locator('#add-item').selectOption('infinityedge');
await page.locator('#add-item-button').click();
await page.waitForFunction(()=>document.querySelector('#extras').textContent.includes('无尽之刃'));
await page.locator('#lineups-panel').screenshot({path:'artifacts/mumu_live_20261202/lineups_panel.png'});
await page.setViewportSize({width:390,height:844});
await page.screenshot({path:'artifacts/mumu_live_20261202/lineups_mobile.png',fullPage:true});
if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('Mobile overflow');
await page.locator('#clear-extras').click();
await page.waitForFunction(()=>document.querySelectorAll('#extras button').length===0);
if(errors.length)throw Error(errors.join('\n'));
console.log(JSON.stringify({manualChampion:true,manualItem:true,threeLineups:true,clear:true,mobileOverflow:false,pageErrors:errors}));
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
