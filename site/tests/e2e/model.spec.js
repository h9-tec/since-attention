import { test, expect } from '@playwright/test';

const ready = (page) => page.waitForFunction(() => document.body.dataset.ready === '1');
const watchErrors = (page) => {
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(String(e)));
  return errors;
};
const noBlanks = async (page) => {
  const text = await page.locator('main').innerText();
  expect(text).not.toMatch(/\bundefined\b|\bnull\b|NaN/);
};

test('formerly gated Llama 3.1 and Llama 4 draw their spec sheets', async ({ page }) => {
  // Both configs were fetched after the licences were accepted (data/fetch_report.json), so
  // neither page shows the not-fetched message any more.
  const errors = watchErrors(page);
  await page.goto('./model.html?m=llama-3-1');
  await ready(page);
  await expect(page.locator('h1')).toHaveText('Llama 3.1');
  await expect(page.locator('.not-fetched')).toHaveCount(0);
  await expect(page.locator('svg.block')).toHaveCount(1);
  await expect(page.locator('main')).toContainText('Meta');
  await noBlanks(page);
  await page.goto('./model.html?m=llama-4');
  await ready(page);
  await expect(page.locator('h1')).toHaveText('Llama 4');
  await expect(page.locator('.not-fetched')).toHaveCount(0);
  await expect(page.locator('svg.block')).toHaveCount(1);
  await expect(page.locator('main')).toContainText('chunked local attention');
  await noBlanks(page);
  expect(errors).toEqual([]);
});

test('missing model says the repo has no config.json', async ({ page }) => {
  await page.goto('./model.html?m=mpt-7b');
  await ready(page);
  await expect(page.locator('.not-fetched')).toContainText('Config not fetched: missing (repo has no config.json)');
  await noBlanks(page);
});

test('spec sheet draws the block and links every value to the pinned config', async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto('./model.html?m=llama-2');
  await ready(page);
  await expect(page.locator('h1')).toHaveText('Llama 2');
  const keys = await page.$$eval('svg.block g.row', (els) => els.map((e) => e.dataset.key));
  expect(keys).toEqual(['d-n1', 'd-attn', 'd-n2', 'd-ffn']);
  await expect(page.locator('svg.block g.row[data-key="d-attn"]')).toContainText('64 query heads, 8 KV heads');
  const hrefs = await page.$$eval('#fields td a', (as) => as.map((a) => a.getAttribute('href')));
  expect(hrefs.length).toBeGreaterThan(10);
  for (const h of hrefs) expect(h).toMatch(/^https:\/\/huggingface\.co\/meta-llama\/Llama-2-70b-hf\/blob\/[0-9a-f]{40}\/config\.json$/);
  await noBlanks(page);
  expect(errors).toEqual([]);
});

test('hybrid sheet draws the inner frame from layer_mix', async ({ page }) => {
  await page.goto('./model.html?m=kimi-linear');
  await ready(page);
  await expect(page.locator('svg.block g.row[data-key="l-lin"]')).toContainText('Kimi Delta Attention');
  await expect(page.locator('svg.block rect.frame.inner')).toHaveCount(1);
});

test('closed model shows reported facts with confidence, no diagram', async ({ page }) => {
  await page.goto('./model.html?m=gpt-4');
  await ready(page);
  await expect(page.locator('h1')).toHaveText('GPT-4');
  await expect(page.locator('.lead')).toContainText('OpenAI, released March 2023');
  await expect(page.locator('main')).toContainText('architecture not published; reported facts only');
  await expect(page.locator('svg.block')).toHaveCount(0);
  const rows = page.locator('#reported tbody tr');
  expect(await rows.count()).toBeGreaterThan(2);
  await expect(page.locator('#reported .conf').first()).toBeVisible();
  for (const a of await page.locator('#reported td.src a').all()) await expect(a).toHaveAttribute('href', /^https?:\/\//);
  await noBlanks(page);
});

test('compare llama-2 vs qwen-3-5 highlights attention and moe', async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto('./model.html?m=llama-2&vs=qwen-3-5');
  await ready(page);
  await expect(page.locator('svg.block')).toHaveCount(2);
  await expect(page.locator('#diff tr[data-field="attention"]')).toHaveClass(/differs/);
  await expect(page.locator('#diff tr[data-field="moe"]')).toHaveClass(/differs/);
  await expect(page.locator('#diff tr[data-field="norm"]')).not.toHaveClass(/differs/);
  await expect(page.locator('svg.block').nth(1).locator('g.row[data-key="l-lin"]')).toHaveCount(1);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  expect(errors).toEqual([]);
});

test('compare picker changes a model', async ({ page }) => {
  await page.goto('./model.html?m=llama-2&vs=qwen-3-5');
  await ready(page);
  await page.locator('#pick-vs').selectOption('deepseek-v3');
  await page.waitForURL(/vs=deepseek-v3/);
  await ready(page);
  await expect(page.locator('#diff tr[data-field="attention"] td').nth(1)).toContainText('latent');
});

test('unknown model not found', async ({ page }) => {
  await page.goto('./model.html?m=zzz');
  await ready(page);
  await expect(page.locator('main')).toContainText('No model with the id "zzz"');
  await expect(page.locator('main a[href="./"]')).toHaveCount(1);
  await expect(page.locator('main a[href="model.html"]')).toHaveCount(1);
});

test('index groups models by year', async ({ page }) => {
  await page.goto('./model.html');
  await ready(page);
  await expect(page.locator('#index h2', { hasText: '2023' })).toHaveCount(1);
  const llama = page.locator('#index a[href="model.html?m=llama-2"]');
  await expect(llama).toHaveCount(1);
  await expect(page.locator('#index li', { has: page.locator('a[href="model.html?m=llama-2"]') })).toContainText(/GQA\s*RoPE\s*dense/);
  await expect(page.locator('#index li', { has: page.locator('a[href="model.html?m=llama-3-1"]') })).toContainText(/GQA\s*RoPE\s*dense/);
  await expect(page.locator('#index a[href="model.html?m=gpt-4"]')).toHaveCount(1);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test.describe('without JavaScript', () => {
  test.use({ javaScriptEnabled: false });
  test('model index is readable', async ({ page }) => {
    await page.goto('./model.html');
    await expect(page.locator('#index a[href="model.html?m=llama-2"]')).toHaveCount(1);
  });
});

test('closed-model names come from the data', async ({ page }) => {
  await page.goto('./model.html?m=mt-nlg');
  await ready(page);
  await expect(page.locator('h1')).toHaveText('Megatron-Turing NLG 530B');
  await expect(page.locator('.lead')).toContainText('Microsoft, NVIDIA');
});

// Every tag on an attention box (positions on the left, QK-norm / output gate / window on the right)
// must be readable: no two tag rectangles may overlap.
async function tagOverlaps(page, sel) {
  return page.$eval(sel, (row) => {
    const rs = [...row.querySelectorAll('g.tagL rect, g.tagR rect')].map((r) => r.getBoundingClientRect());
    const hits = [];
    for (let i = 0; i < rs.length; i++) for (let j = i + 1; j < rs.length; j++) {
      const a = rs[i], b = rs[j];
      if (a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5) hits.push([i, j]);
    }
    return { n: rs.length, hits };
  });
}

test('Qwen3.5 attention tags do not overlap on the home 2026 hero', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('./');
  await page.waitForFunction(() => typeof window.__setYear === 'function');
  await page.evaluate(() => window.__setYear(2026));
  const r = await tagOverlaps(page, '#block g.row[data-key="d-attn"]');
  expect(r.n).toBe(2); // the hand-checked 2026 figure has partial RoPE and the output gate (no QK-norm flag)
  expect(r.hits).toEqual([]);
});

test('Qwen3.5 attention tags do not overlap on its spec sheet', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('./model.html?m=qwen-3-5');
  await ready(page);
  const r = await tagOverlaps(page, 'svg.block g.row[data-key="d-attn"]');
  expect(r.n).toBe(3);
  expect(r.hits).toEqual([]);
});

test('falcon-h1 draws attention and Mamba-2 side by side', async ({ page }) => {
  await page.goto('./model.html?m=falcon-h1');
  await ready(page);
  const pair = page.locator('svg.block g.row[data-key="d-pair"]');
  await expect(pair).toContainText('Attention');
  await expect(pair).toContainText('Mamba-2');
  await expect(page.locator('svg.block rect.frame.inner')).toHaveCount(0);
});

test('data hrefs are http(s) only', async ({ page }) => {
  for (const q of ['?m=llama-2', '?m=gpt-4', '?m=llama-3-1', '?m=llama-2&vs=qwen-3-5']) {
    await page.goto(`./model.html${q}`);
    await ready(page);
    const bad = await page.$$eval('main a[href]', (as) => as.map((a) => a.getAttribute('href')).filter((h) => /^[a-z][a-z0-9+.-]*:/i.test(h) && !/^https?:/i.test(h)));
    expect(bad).toEqual([]);
  }
});
