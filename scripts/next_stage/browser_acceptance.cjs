/* Browser testing of our own local app. Screenshots contain actual model output. */
const { chromium } = require('@playwright/test');
const fs = require('fs');
const path = require('path');
const project = path.resolve(__dirname, '../..');
const output = path.join(project, 'artifacts/next_stage_20261115');
const screenshots = path.join(output, 'screenshots');
fs.mkdirSync(screenshots, { recursive: true });
const base = process.env.PIECE_DEMO_URL || 'http://127.0.0.1:8766';

(async () => {
  // Reuse installed Chrome; do not download another browser/runtime.
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({ viewport: { width: 1540, height: 1100 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  // HTTP failures are checked with their URL below; the deliberate rejection is expected.
  page.on('console', m => { if (m.type() === 'error' && !m.text().startsWith('Failed to load resource:')) errors.push(m.text()); });
  page.on('response', r => { if (r.status() >= 400 && !(r.url().endsWith('/api/review') && r.status() === 400)) errors.push(`${r.status()} ${r.url()}`); });
  const report = { browser: 'Playwright Chromium', screenshots_are_actual_browser_renders: true, tests: [], errors };
  try {
    await page.goto(base + '/');
    await page.waitForFunction(() => document.querySelectorAll('#sample option').length > 1);
    const sample = await page.locator('#sample option').nth(1).getAttribute('value');
    await page.selectOption('#sample', sample);
    await page.getByRole('button', { name: '运行棋子检测', exact: true }).click();
    await page.waitForFunction(() => document.getElementById('message').textContent.startsWith('推理完成'), null, { timeout: 120000 });
    await page.waitForFunction(() => [...document.querySelectorAll('#demo img')].every(x => x.complete && x.naturalWidth > 0));
    const run = await page.locator('#run-select').inputValue();
    const count = Number(await page.locator('#piece-count').textContent());
    if (count <= 0) throw new Error('Actual sample had no detections');
    const cropCount = await page.locator('#demo-gallery .crop').count();
    if (cropCount !== count) throw new Error('Gallery count differs from metadata');
    await page.screenshot({ path: path.join(screenshots, '05_演示程序运行页面.png'), fullPage: true });
    await page.locator('#preview').screenshot({ path: path.join(screenshots, '02_检测完整画面.png') });
    await page.locator('#demo-gallery').screenshot({ path: path.join(screenshots, '03_自动裁剪棋子结果.png') });
    report.tests.push({ name: 'Select actual sample and click real detection', passed: true, run_id: run, count });
    // Exercise the actual browser file upload and base64 server path as well.
    await page.locator('#file').setInputFiles(sample);
    await page.getByRole('button', { name: '运行棋子检测', exact: true }).click();
    await page.waitForFunction(() => document.getElementById('message').textContent.startsWith('推理完成'), null, { timeout: 120000 });
    report.tests.push({ name: 'Upload actual screenshot and run inference', passed: true, count: Number(await page.locator('#piece-count').textContent()) });
    const uploadedRun = await page.locator('#run-select').inputValue();
    const stateAfterUpload = await (await page.request.get(base + '/api/state')).json();
    const uploaded = stateAfterUpload.runs.find(r => r.run_id === uploadedRun);
    if (!uploaded || !uploaded.records.every(r => r.source_group === 'capture1')) throw new Error('Re-uploaded development screenshot lost its protected group');
    report.tests.push({ name: 'Uploaded development screenshot retains capture1 isolation by original hash', passed: true });
    await page.goto(base + '/review#' + run);
    await page.waitForFunction(() => document.querySelectorAll('#review-gallery .crop').length > 0 && document.getElementById('context').width > 300);
    if (await page.locator('#hero').inputValue()) throw new Error('Hero identity must have no default guess');
    if (await page.locator('#source-group').inputValue() !== 'capture1' || !(await page.locator('#source-group').isDisabled())) throw new Error('Protected development group must be locked');
    await page.getByRole('button', { name: '保存当前身份审核' }).click();
    await page.waitForFunction(() => document.getElementById('review-message').textContent.includes('Explicit identity'));
    report.tests.push({ name: 'Unconfirmed review rejected; identity remains unknown', passed: true });
    // Reload clears the test error message, while preserving the real unreviewed state.
    await page.reload();
    await page.waitForFunction(() => document.querySelectorAll('#review-gallery .crop').length > 0 && document.getElementById('context').width > 300);
    await page.waitForFunction(() => [...document.querySelectorAll('#review img')].every(x => x.complete && x.naturalWidth > 0));
    await page.screenshot({ path: path.join(screenshots, '04_英雄身份标注审核页面.png'), fullPage: true });
    await page.getByRole('button', { name: '导出已审核分类数据' }).click();
    await page.waitForFunction(() => document.getElementById('export-result').textContent.includes('已导出 0 张'));
    report.tests.push({ name: 'Export excludes all unreviewed identity crops', passed: true });
    await page.goto(base + '/audit');
    await page.waitForFunction(() => document.querySelectorAll('#category-table tr').length === 4);
    await page.screenshot({ path: path.join(screenshots, '01_数据集统计结果.png'), fullPage: true });
    report.tests.push({ name: 'Audit and four category manifests rendered', passed: true });
    const traversal = await page.request.get(base + '/files/%2e%2e%2f%2e%2e%2fREADME.md');
    if (![403, 404].includes(traversal.status())) throw new Error('Traversal was not blocked');
    report.tests.push({ name: 'File access restricted to output directory', passed: true });
    if (errors.length) throw new Error('Browser errors: ' + errors.join('; '));
    report.passed = true;
  } catch (e) {
    report.passed = false;
    report.failure = e.stack;
    process.exitCode = 1;
  } finally {
    fs.mkdirSync(path.join(output, 'acceptance'), { recursive: true });
    fs.writeFileSync(path.join(output, 'acceptance/browser_acceptance.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report, null, 2));
    await browser.close();
  }
})();
