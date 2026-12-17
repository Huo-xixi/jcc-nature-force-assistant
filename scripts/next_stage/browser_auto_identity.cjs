/* Browser acceptance of the actual local automatic-identity demo. */
const { chromium } = require('@playwright/test');
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '../..');
const out = path.join(root, 'artifacts/auto_identity_20261115');
const base = process.env.GOLDEN_AUTO_URL || 'http://127.0.0.1:8767';
const shots = path.join(out, 'screenshots');
fs.mkdirSync(shots, { recursive: true });
(async () => {
  const browser = await chromium.launch({headless:true, channel:'chrome'});
  const page = await browser.newPage({viewport:{width:1540,height:1050},deviceScaleFactor:1});
  const report = {tests:[],errors:[],actual_browser_screenshots:true,url:base};
  page.on('pageerror', e => report.errors.push(e.message));
  page.on('response', r => { if(r.status()>=400 && !r.url().includes('/files/../')) report.errors.push(`${r.status()} ${r.url()}`); });
  const pass=(name,extra={})=>report.tests.push({name,passed:true,...extra});
  async function run() {
    await page.getByRole('button',{name:'运行自动检测与识别',exact:true}).click();
    await page.waitForFunction(()=>document.getElementById('message').textContent.startsWith('推理完成'),null,{timeout:120000});
    await page.waitForFunction(()=>[...document.querySelectorAll('#results img')].every(x=>x.complete&&x.naturalWidth>0));
    const id=await page.locator('#run').inputValue();
    const state=await (await page.request.get(base+'/api/state')).json();
    return state.runs.find(r=>r.run_id===id);
  }
  try {
    await page.goto(base+'/');
    await page.waitForFunction(()=>document.getElementById('message').textContent.includes('服务已连接'));
    let state=await (await page.request.get(base+'/api/state')).json();
    if(state.api_version!=='auto_identity_v1'||!state.automatic_identity_available)throw Error('Wrong or unprepared service');
    if(await page.locator('input[type=text],select[name=hero]').count())throw Error('Automatic flow unexpectedly asks for identity labels');
    pass('New automatic service and no per-image identity form');
    const sample=state.samples[0].path;
    await page.selectOption('#sample',sample);
    let data=await run();
    if(data.count<=0||!data.automatic_identity)throw Error('No actual detection/identity results');
    const named=data.records.filter(x=>x.hero_id).length;
    if(named===0)throw Error('Expected actual baseline screenshot to produce some experimental candidates');
    if(await page.locator('#board-gallery .tile').count()!==data.count)throw Error('Crop gallery mismatch');
    if(!data.records.some(x=>x.hero_name==='unknown'))throw Error('Expected actual weak predictions to remain unknown');
    pass('Run real screenshot: YOLO, crops, automatic shop/3D candidates and unknown',{run_id:data.run_id,count:data.count,named});
    await page.screenshot({path:path.join(shots,'05_自动身份识别演示页面.png'),fullPage:true});
    await page.locator('#preview').screenshot({path:path.join(shots,'02_真实检测与身份画面.png')});
    await page.locator('#board-gallery').screenshot({path:path.join(shots,'03_真实棋子自动裁剪.png')});
    await page.locator('#shop-gallery').screenshot({path:path.join(shots,'04_真实商店自动识别.png')});
    await page.locator('.locate').first().click();
    await page.waitForFunction(()=>document.getElementById('context').width>1000);
    pass('Crop button displays its real source position');
    for(const id of ['json','csv','identity-json']){
      const response=await page.request.get(base+await page.locator('#'+id).getAttribute('href'));
      if(response.status()!==200)throw Error('Result download failed '+id);
    }
    pass('JSON, CSV and identity provenance downloads');
    await page.locator('#file').setInputFiles(sample);
    data=await run();
    if(!data.records.every(x=>x.source_group==='capture7'))throw Error('Uploaded original lost its source group');
    pass('Upload actual screenshot and recover source group by original hash');
    const protectedSample=state.samples.find(x=>x.id.startsWith('capture1_'));
    if(!protectedSample)throw Error('Protected dev sample missing');
    await page.locator('#file').setInputFiles(protectedSample.path);
    data=await run();
    if(!data.records.every(x=>x.source_group==='capture1'))throw Error('Protected development screenshot lost isolation');
    pass('Uploaded original development screenshot retains capture1 isolation');
    const db=JSON.parse(fs.readFileSync(path.join(out,'hero_database.json'),'utf8'));
    const sqlite=path.join(out,'hero_database.sqlite3');
    if(db.heroes.length!==74||!fs.existsSync(sqlite))throw Error('Catalog database incomplete');
    const ledger=path.join(out,'identity_review/events.jsonl');
    if(fs.existsSync(ledger)&&fs.readFileSync(ledger,'utf8').trim())throw Error('Automatic prediction wrote human reviews');
    pass('No automatic prediction is promoted to human truth');
    for(const file of ['第一阶段可行性报告.md','自动身份识别开发报告.md','catalog_summary.json']){
      if((await page.request.get(base+'/files/'+encodeURIComponent(file))).status()!==200)throw Error('Report download failed '+file);
    }
    pass('Feasibility, development report and catalog statistics accessible');
    if(report.errors.length)throw Error(report.errors.join('; '));
    report.passed=true;
  } catch(e) {
    report.passed=false;report.failure=e.stack;process.exitCode=1;
  } finally {
    fs.writeFileSync(path.join(out,'acceptance/browser_acceptance.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify(report,null,2));
    await browser.close();
  }
})();
