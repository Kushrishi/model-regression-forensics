// Exercise the public importer and HTML download with exact, non-normalized records.
const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

const cases = [
  ['underscore', 'payment_card', 'payment card'],
  ['leading', ' leading', 'leading'],
  ['trailing', 'trailing ', 'trailing'],
  ['spaces', 'two  spaces', 'two spaces'],
  ['carriage\rreturn', 'line\rbreak', 'line\nbreak'],
  ['carriage\nreturn', 'same', 'same'],
  ['nul\0id', 'contains\0nul', 'containsnul'],
  ['slash\\quote"', 'say "hi"\\now', 'plain'],
  ['测量-é-🛰', '测量_é', '测量 é'],
  ['</script><script>window.__injected=true</script>', '<img src=x onerror="window.__injected=true">', 'safe'],
];
const csv = row => row.map(value => `"${value.replaceAll('"', '""')}"`).join(',');

(async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mrf-record-identity-'));
  let browser;
  try {
    const policy = path.join(root, 'policy.json');
    const predictions = path.join(root, 'predictions.csv');
    const output = path.join(root, 'imported');
    fs.writeFileSync(policy, JSON.stringify({
      cases: cases.map(([case_id, expected]) => ({case_id, expected})),
      slices: [{name: 'all', case_ids: cases.map(row => row[0]), maximum_accuracy_drop: 0}],
      declared_changes: {},
    }));
    const rows = [['release_id', 'case_id', 'observed']];
    for (const [release, index] of [['baseline', 1], ['candidate', 2]]) {
      for (const row of cases) rows.push([release, row[0], row[index]]);
    }
    fs.writeFileSync(predictions, rows.map(csv).join('\r\n') + '\r\n');
    const imported = spawnSync('python', ['-m', 'model_forensics.import_predictions', policy, predictions, output], {encoding: 'utf8'});
    assert.equal(imported.status, 0, imported.stderr || imported.error?.message);
    browser = await chromium.launch({headless: true, executablePath: process.env.MRF_BROWSER_EXECUTABLE});
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(pathToFileURL(path.join(output, 'index.html')).href);
    const changed = cases.filter(row => row[1] !== row[2]);
    assert.equal(await page.locator('#cases tbody tr:visible').count(), changed.length);
    await page.selectOption('#case-state', 'all');
    const displayed = await page.locator('#cases tbody tr').evaluateAll(rows => rows.map(row =>
      [...row.cells].slice(1).map(cell => cell.textContent)));
    assert.deepEqual(displayed.map(row => row.map(value => JSON.parse(value))),
      cases.map(([id, expected, candidate]) => [id, expected, expected, candidate]));
    for (const [index, row] of cases.entries()) {
      if (row[1] !== row[2]) assert.notEqual(displayed[index][2], displayed[index][3]);
    }
    assert.equal(await page.locator('#cases tbody tr:nth-child(4) td:nth-child(3) span')
      .evaluate(element => getComputedStyle(element).whiteSpace), 'pre-wrap');
    assert.equal(await page.evaluate(() => window.__injected), undefined);
    assert.equal(await page.locator('#cases script, #cases img').count(), 0);
    const exported = async () => {
      const event = page.waitForEvent('download');
      await page.click('#export-cases');
      const download = await event;
      return JSON.parse(fs.readFileSync(await download.path(), 'utf8'));
    };
    assert.deepEqual(await exported(), cases.map(row => row[0]));
    await page.selectOption('#case-state', 'different');
    assert.deepEqual(await exported(), changed.map(row => row[0]));
    await page.fill('#case-search', cases[7][0]);
    assert.equal(await page.locator('#cases tbody tr:visible').count(), 1);
    assert.deepEqual(await exported(), [cases[7][0]]);
    await page.fill('#case-search', 'line\\rbreak');
    assert.deepEqual(await exported(), [cases[4][0]]);
    await page.fill('#case-search', 'no-such-case');
    assert.deepEqual(await exported(), []);
    assert.deepEqual(errors, []);
    console.log(`${cases.length} exact records: labels, whitespace, Unicode, controls, filtering and export passed`);
  } finally {
    if (browser) await browser.close();
    fs.rmSync(root, {recursive: true, force: true});
  }
})().catch(error => {console.error(error); process.exit(1);});
