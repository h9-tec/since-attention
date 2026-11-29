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

test('gated model shows not-fetched message', async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto('./model.html?m=llama-3-1');
  await ready(page);
  await expect(page.locator('h1')).toHaveText('Llama 3.1');
  await expect(page.locator('.not-fetched')).toContainText('Config not fetched: gated (licence not accepted)');
  await expect(page.locator('svg.block')).toHaveCount(0);
  await expect(page.locator('main')).toContainText('Meta');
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

test('index groups models by year and marks gated ones', async ({ page }) => {
  await page.goto('./model.html');
  await ready(page);
  await expect(page.locator('#index h2', { hasText: '2023' })).toHaveCount(1);
  const llama = page.locator('#index a[href="model.html?m=llama-2"]');
  await expect(llama).toHaveCount(1);
  await expect(page.locator('#index li', { has: page.locator('a[href="model.html?m=llama-2"]') })).toContainText(/GQA\s*RoPE\s*dense/);
  await expect(page.locator('#index li', { has: page.locator('a[href="model.html?m=llama-3-1"]') })).toContainText('gated');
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
