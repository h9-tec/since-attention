import { test, expect } from '@playwright/test';

const ready = (page) => page.waitForFunction(() => typeof window.__setYear === 'function' && document.querySelectorAll('#block g.row').length > 0);
const rowKeys = (page) => page.$$eval('#block g.row', (els) => els.map((e) => e.dataset.key));

test('fast scrub keeps 8 rows', async ({ page }) => {
  await page.goto('./');
  await ready(page);
  await page.evaluate(() => window.__setYear(2026));
  await page.waitForTimeout(900);
  expect(await rowKeys(page)).toHaveLength(8);
  await page.evaluate(() => window.__setYear(2017));
  await page.waitForTimeout(50);
  await page.evaluate(() => window.__setYear(2026));
  await page.waitForTimeout(850);
  const keys = await rowKeys(page);
  expect(keys).toHaveLength(8);
  expect(keys.filter((k) => k === 'l-lin')).toHaveLength(1);
  expect(await page.locator('#block g.row[data-key="l-lin"]').evaluate((e) => getComputedStyle(e).opacity)).toBe('1');
});

test('reduced motion snaps', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('./');
  await ready(page);
  const snap = await page.evaluate(() => {
    window.__setYear(2026);
    const rows = [...document.querySelectorAll('#block g.row')];
    return {
      n: rows.length,
      rows: rows.map((e) => {
        const m = new DOMMatrix(getComputedStyle(e).transform);
        const t = e.style.transform.match(/translate\(([-\d.]+)px, ([-\d.]+)px\)/);
        return { key: e.dataset.key, op: getComputedStyle(e).opacity, x: m.e, y: m.f, tx: +t[1], ty: +t[2] };
      }),
    };
  });
  expect(snap.n).toBe(8);
  for (const r of snap.rows) {
    expect(r.op, r.key).toBe('1');
    expect(r.x, r.key).toBeCloseTo(r.tx, 3);
    expect(r.y, r.key).toBeCloseTo(r.ty, 3);
  }
});

test('no console errors', async ({ page }) => {
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto('./');
  await ready(page);
  for (let y = 2017; y <= 2026; y++) { await page.evaluate((v) => window.__setYear(v), y); await page.waitForTimeout(60); }
  await page.waitForTimeout(600);
  expect(errors).toEqual([]);
});

test('keyboard moves the year and change items link to their lane', async ({ page }) => {
  await page.goto('./');
  await ready(page);
  await expect(page.locator('#changes a').first()).toHaveAttribute('href', 'lane.html?l=attention#mha');
  await page.locator('#year').focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('#year-out')).toHaveText('2018');
  await expect(page.locator('#ref-model')).toHaveText('GPT-1, 117M');
  await page.keyboard.press('End');
  await expect(page.locator('#year-out')).toHaveText('2026');
  await expect(page.locator('#changes a').first()).toHaveAttribute('href', 'lane.html?l=attention#gated-deltanet');
});

test('spec facts show their basis', async ({ page }) => {
  await page.goto('./');
  await ready(page);
  await page.evaluate(() => window.__setYear(2024));
  const layers = page.locator('#spec [data-fact="layers"]');
  await expect(layers).toContainText('61 (3 dense, 58 MoE)');
  await expect(layers.locator('.basis')).toHaveText('config');
  await page.evaluate(() => window.__setYear(2020));
  await expect(page.locator('#spec [data-fact="context"] .basis')).toContainText('reported');
  await expect(page.locator('#spec [data-fact="context"] .basis')).toContainText('confirmed');
});

test('nav and footer provenance', async ({ page }) => {
  await page.goto('./');
  const nav = page.locator('header nav');
  await expect(nav.getByRole('link', { name: 'Parts' })).toHaveAttribute('href', 'lane.html');
  for (const n of ['Models', 'Closed models', 'Trends', 'Data']) await expect(nav.getByRole('link', { name: n, exact: true })).toBeVisible();
  await expect(page.locator('footer')).toContainText(/Built \d{4}-\d{2}-\d{2} from \d+ papers and \d+ model configs/);
});

test('no requests leave the site', async ({ page, baseURL }) => {
  const outside = [];
  page.on('request', (r) => { if (!r.url().startsWith(new URL(baseURL).origin) && !r.url().startsWith('data:')) outside.push(r.url()); });
  await page.goto('./');
  await ready(page);
  await page.evaluate(() => document.fonts.ready);
  expect(outside).toEqual([]);
  const families = await page.evaluate(() => [...document.fonts].filter((f) => f.status === 'loaded').map((f) => f.family.replace(/"/g, '')));
  expect(families).toEqual(expect.arrayContaining(['Computer Modern Serif', 'STIX Two Text', 'Computer Modern Typewriter']));
});

test.describe('without JavaScript', () => {
  test.use({ javaScriptEnabled: false });
  test('home shows a readable fallback', async ({ page }) => {
    await page.goto('./');
    await expect(page.locator('h1')).toBeVisible();
    await expect(page.locator('.noscript')).toBeVisible();
    expect(await page.locator('img.noscript-fig').evaluate((i) => i.complete && i.naturalWidth > 0)).toBe(true);
    await expect(page.locator('.year-ctl')).toBeHidden();
    await expect(page.locator('#changes a').first()).toHaveAttribute('href', 'lane.html?l=attention#mha');
    await expect(page.locator('#spec [data-fact="layers"]')).toContainText('6 encoder, 6 decoder');
    await expect(page.locator('header nav').getByRole('link', { name: 'Parts' })).toBeVisible();
    await expect(page.locator('footer')).toContainText(/Built \d{4}/);
  });
});

for (const p of ['lane', 'model', 'closed', 'trends', 'data']) {
  test(`${p} shell has nav and footer`, async ({ page }) => {
    await page.goto(`./${p}.html`);
    await expect(page.locator('header nav')).toBeVisible();
    await expect(page.locator('footer')).toContainText(/Built/);
  });
}

test('mode toggle switches to blackboard and remembers it', async ({ page }) => {
  await page.goto('./');
  const b = page.locator('#mode');
  await expect(b).toHaveText('Blackboard');
  await b.click();
  await expect(page.locator('html')).toHaveAttribute('data-mode', 'dark');
  await expect(b).toHaveAttribute('aria-pressed', 'true');
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-mode', 'dark');
});

test('paper (light) is the default even when the system prefers dark', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('./');
  await expect(page.locator('#mode')).toHaveText('Blackboard');
  await expect(page.locator('#mode')).toHaveAttribute('aria-pressed', 'false');
  expect(await page.evaluate(() => document.documentElement.dataset.mode)).toBeUndefined();
  const bg = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  const paper = await page.evaluate(() => { const d = document.createElement('div'); d.style.color = 'oklch(98.4% 0.005 95)'; document.body.append(d); const c = getComputedStyle(d).color; d.remove(); return c; });
  expect(bg).toBe(paper);
});

test('no sideways scroll', async ({ page }) => {
  await page.goto('./');
  await ready(page);
  for (const y of [2017, 2024, 2026]) {
    await page.evaluate((v) => window.__setYear(v), y);
    await page.waitForTimeout(500);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  }
});
