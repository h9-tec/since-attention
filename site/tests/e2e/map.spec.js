import { test, expect } from '@playwright/test';

// The map loads papers.json lazily, once its section nears the viewport.
async function openMap(page) {
  await page.goto('./');
  await page.locator('#lanes').scrollIntoViewIfNeeded();
  await page.waitForFunction(() => typeof window.__selectPaper === 'function' && document.querySelectorAll('#map g.st').length > 900);
}

test('papers.json is not fetched on first paint, only when the map nears', async ({ page }) => {
  const seen = [];
  page.on('request', (r) => seen.push(new URL(r.url()).pathname));
  await page.goto('./');
  await page.waitForLoadState('networkidle');
  expect(seen.some((p) => p.endsWith('/data/papers.json'))).toBe(false);
  await page.locator('#lanes').scrollIntoViewIfNeeded();
  await page.waitForFunction(() => document.querySelectorAll('#map g.st').length > 900);
  expect(seen.some((p) => p.endsWith('/data/papers.json'))).toBe(true);
});

test('the hero button points at the map', async ({ page }) => {
  await page.goto('./');
  await expect(page.locator('.hero-text a.primary')).toHaveAttribute('href', '#lanes');
});

test('every station hittable at k=1', async ({ page }) => {
  await openMap(page);
  const misses = await page.evaluate(() => {
    const out = [];
    for (const g of document.querySelectorAll('#map g.st')) {
      g.scrollIntoView({ block: 'center', inline: 'center' });
      const r = g.querySelector('circle').getBoundingClientRect();
      const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
      if (hit?.closest('g.st') !== g) out.push(g.getAttribute('aria-label').split(',')[0]);
    }
    return out;
  });
  expect(misses).toEqual([]);
  expect(await page.locator('#map g.st').count()).toBeGreaterThanOrEqual(921);
});

test('tab does not change selection', async ({ page }) => {
  await openMap(page);
  await expect(page.locator('.d-empty')).toBeVisible(); // nothing is selected until the reader picks a station
  const name = page.locator('#d-name');
  await page.locator('#map g.st').nth(40).focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('.d-empty')).toBeHidden();
  const before = await name.textContent();
  expect(before).toBe(await page.locator('#map g.st').nth(40).evaluate((g) => g.__data__.name));
  for (let i = 0; i < 6; i++) await page.keyboard.press('Tab');
  await expect(name).toHaveText(before);
  const focused = await page.evaluate(() => {
    const a = document.activeElement;
    return { st: a.matches('#map g.st'), on: a.classList.contains('on'), name: a.__data__.name };
  });
  expect(focused.st).toBe(true);
  expect(focused.on).toBe(true); // focus highlights
  await page.keyboard.press('Enter');
  await expect(name).toHaveText(focused.name);
  await page.keyboard.press('Tab');
  await page.keyboard.press(' ');
  await expect(name).not.toHaveText(focused.name);
});

test('detail panel: builds on, built upon by with N more, shipped in, open part', async ({ page }) => {
  await openMap(page);
  await page.evaluate(() => window.__selectPaper('mha'));
  await expect(page.locator('#d-name')).toHaveText('Multi-head attention');
  await expect(page.locator('#d-builds')).toHaveText('None in the inventory');
  await expect(page.locator('#d-shipped')).toContainText('Transformer base/big');
  await expect(page.locator('#d-open')).toHaveAttribute('href', 'lane.html?l=attention#mha');
  const more = page.locator('#d-kids button.more');
  await expect(more).toHaveText(/^\d+ more$/);
  const n = Number((await more.textContent()).split(' ')[0]);
  await more.click();
  await expect(page.locator('#d-kids button.jump')).toHaveCount(8 + n);
  await page.locator('#d-kids button.jump').first().click();
  await expect(page.locator('#d-name')).not.toHaveText('Multi-head attention');
});

test('search selects a paper', async ({ page }) => {
  await openMap(page);
  expect(await page.locator('#find-list option').count()).toBeGreaterThan(900);
  await page.fill('#find', 'YaRN');
  await page.locator('#find').dispatchEvent('change');
  await expect(page.locator('#d-name')).toContainText('YaRN');
});

test('ctrl+wheel zooms, plain wheel scrolls the page', async ({ page, isMobile }) => {
  test.skip(isMobile, 'wheel is a desktop gesture');
  await openMap(page);
  const k = () => page.evaluate(() => window.__mapZoom().k);
  const box = await page.locator('#map').boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + 200);
  await page.mouse.wheel(0, 300);
  expect(await k()).toBe(1);
  await page.keyboard.down('Control');
  await page.mouse.wheel(0, -400);
  await page.keyboard.up('Control');
  await expect.poll(k).toBeGreaterThan(1.2);
});

test('roots band marks the years before the 2017 paper', async ({ page }) => {
  await openMap(page);
  await expect(page.locator('#map .roots text')).toHaveText('before the 2017 paper');
});

test('adoption strip: one sparkline per config-backed lane, last value with share and n', async ({ page }) => {
  await page.goto('./');
  const items = page.locator('.strip li');
  await expect(items).toHaveCount(5);
  await expect(page.locator('.strip')).toContainText('hybrid models');
  for (let i = 0; i < 5; i++) {
    await expect(items.nth(i).locator('.last')).toHaveText(/^\d+%$/);
    await expect(items.nth(i).locator('.last-n')).toHaveText(/^n=\d+$/);
    await expect(items.nth(i).locator('svg .n')).not.toHaveCount(0); // every point shows its n
  }
});

test('no console errors on the map', async ({ page }) => {
  const errs = [];
  page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  page.on('pageerror', (e) => errs.push(String(e)));
  await openMap(page);
  await page.evaluate(() => window.__selectPaper('yarn'));
  await page.waitForTimeout(600);
  expect(errs).toEqual([]);
});

test.describe('without JavaScript', () => {
  test.use({ javaScriptEnabled: false });
  test('the map section falls back to the list of parts and the strip', async ({ page }) => {
    await page.goto('./');
    await expect(page.locator('#lanes .toc a')).toHaveCount(12);
    await expect(page.locator('.strip li')).toHaveCount(5);
    await expect(page.locator('.map-tools')).toBeHidden();
  });
});
