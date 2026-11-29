import { test, expect } from '@playwright/test';

// The map loads papers.json lazily, once its section nears the viewport.
// Phones (40rem or less) get the vertical timeline instead (phone timeline tests below).
const phoneSkip = () => test.skip(test.info().project.name === 'phone', 'phones show the timeline, not the map');
async function openMap(page) {
  phoneSkip();
  await page.goto('./');
  await page.locator('#lanes').scrollIntoViewIfNeeded();
  await page.waitForFunction(() => typeof window.__selectPaper === 'function' && document.querySelectorAll('#map g.st').length > 900);
}

test('papers.json is not fetched on first paint, only when the map nears', async ({ page }) => {
  phoneSkip();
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
  await page.evaluate(() => window.__mapReset()); // phones open zoomed on 2019 to 2026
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

const active = (page) => page.evaluate(() => {
  const a = document.activeElement;
  const d = a?.__data__;
  return { inMap: !!a?.closest?.('#map'), st: !!a?.matches?.('#map g.st'), on: !!a?.classList?.contains('on'), id: d?.id, name: d?.name, lane: d?.lane, t: d?.t, label: a?.getAttribute?.('aria-label') };
});

test('map is one tab stop', async ({ page }) => {
  await openMap(page);
  expect(await page.locator('#map g.st[tabindex="0"]').count()).toBe(1);
  await page.locator('#find').focus();
  await page.keyboard.press('Tab');
  const a = await active(page);
  expect(a.st).toBe(true);
  expect(a.label).toContain(a.name); // the focused station announces itself
  await page.keyboard.press('Tab');
  expect((await active(page)).inMap).toBe(false);
  await page.keyboard.press('Shift+Tab');
  expect((await active(page)).id).toBe(a.id); // back onto the same station
});

test('arrow keys move along a lane', async ({ page }) => {
  await openMap(page);
  await page.locator('#find').focus();
  await page.keyboard.press('Tab');
  const a = await active(page);
  await page.keyboard.press('ArrowRight');
  const b = await active(page);
  expect(b.lane).toBe(a.lane);
  expect(b.t).toBeGreaterThanOrEqual(a.t);
  expect(b.id).not.toBe(a.id);
  expect(b.on).toBe(true); // focus highlights
  expect(await page.locator('#map g.st[tabindex="0"]').count()).toBe(1);
  await page.keyboard.press('ArrowLeft');
  expect((await active(page)).id).toBe(a.id);
  await page.keyboard.press('End');
  const end = await active(page);
  expect(end.lane).toBe(a.lane);
  const maxT = await page.evaluate((lane) => Math.max(...[...document.querySelectorAll('#map g.st')].map((g) => g.__data__).filter((p) => p.lane === lane).map((p) => p.t)), a.lane);
  expect(end.t).toBe(maxT);
  await page.keyboard.press('Home');
  const home = await active(page);
  const minT = await page.evaluate((lane) => Math.min(...[...document.querySelectorAll('#map g.st')].map((g) => g.__data__).filter((p) => p.lane === lane).map((p) => p.t)), a.lane);
  expect(home.lane).toBe(a.lane);
  expect(home.t).toBe(minT); // phones open zoomed on 2019+, so the first focused station need not be the lane's first
  await page.keyboard.press('ArrowDown');
  const down = await active(page);
  expect(down.lane).not.toBe(a.lane);
  await page.keyboard.press('ArrowUp');
  expect((await active(page)).lane).toBe(a.lane);
});

test('moving focus does not change selection; Enter selects', async ({ page }) => {
  await openMap(page);
  await expect(page.locator('.d-empty')).toBeVisible(); // nothing is selected until the reader picks a station
  const name = page.locator('#d-name');
  await page.locator('#find').focus();
  await page.keyboard.press('Tab');
  await page.keyboard.press('Enter');
  const first = await active(page);
  await expect(name).toHaveText(first.name);
  for (let i = 0; i < 3; i++) await page.keyboard.press('ArrowRight');
  await expect(name).toHaveText(first.name);
  const moved = await active(page);
  expect(moved.on).toBe(true);
  await page.keyboard.press('Tab'); // leaves the map, selection stays
  await expect(name).toHaveText(first.name);
  await page.keyboard.press('Shift+Tab');
  await page.keyboard.press(' ');
  await expect(name).toHaveText((await active(page)).name);
});

test('after zoom and pan the map is still one tab stop on a visible station', async ({ page, isMobile }) => {
  await openMap(page);
  const first = await page.locator('#map g.st[tabindex="0"]').evaluate((g) => g.__data__.id);
  // zoom in far from the roving station, then drag, so it ends up off-screen
  await page.evaluate(() => window.__mapZoomTo(6, 'mla'));
  if (!isMobile) {
    await page.locator('#map').scrollIntoViewIfNeeded();
    const b2 = await page.locator('#map').boundingBox();
    await page.mouse.move(b2.x + b2.width / 2, b2.y + 60);
    await page.mouse.down();
    await page.mouse.move(b2.x + b2.width / 2 - 200, b2.y + 60, { steps: 5 });
    await page.mouse.up();
  }
  expect(await page.evaluate((id) => document.querySelector(`#map g.st[data-id="${id}"]`).style.display, first)).toBe('none');
  expect(await page.locator('#map g.st[tabindex="0"]').count()).toBe(1);
  await page.locator('#find').focus();
  await page.keyboard.press('Tab');
  const a = await page.evaluate(() => {
    const el = document.activeElement;
    return { st: el.matches('#map g.st'), display: getComputedStyle(el).display, w: el.getBoundingClientRect().width };
  });
  expect(a.st).toBe(true);
  expect(a.display).not.toBe('none');
  expect(a.w).toBeGreaterThan(0);
});

test('a source that is not http(s) prints as plain text', async ({ page }) => {
  await page.route('**/data/papers.json', async (route) => {
    const res = await route.fetch();
    const papers = await res.json();
    const p = papers.find((q) => q.id === 'gpt2');
    p.source = 'javascript:alert(1)';
    await route.fulfill({ response: res, json: papers });
  });
  await openMap(page);
  await page.evaluate(() => window.__selectPaper('gpt2'));
  await expect(page.locator('#d-cite a')).toHaveCount(0);
  const title = await page.evaluate(() => document.querySelector('#map g.st[data-id="gpt2"]').__data__.title);
  await expect(page.locator('#d-cite')).toContainText(title);
  await page.evaluate(() => window.__selectPaper('rope'));
  await expect(page.locator('#d-cite a')).toHaveAttribute('href', /^https:\/\/arxiv\.org\/abs\//);
});

test('escape clears selection', async ({ page }) => {
  await openMap(page);
  await page.locator('#find').focus();
  await page.keyboard.press('Tab');
  await page.keyboard.press('Enter');
  await expect(page.locator('.d-empty')).toBeHidden();
  await page.keyboard.press('Escape');
  await expect(page.locator('.d-empty')).toBeVisible();
  await expect(page.locator('#detail')).toHaveAttribute('data-empty', '');
  expect(await page.locator('#map .lb.on').count()).toBe(0);
  expect((await active(page)).st).toBe(true); // focus stays on the map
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
  await expect(page.locator('#map .roots text')).toContainText('before the 2017 paper');
  await expect(page.locator('#map .roots text')).toContainText('(not to scale)');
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

test.describe('phone timeline', () => {
  test.beforeEach(() => test.skip(test.info().project.name !== 'phone', 'the timeline is the phone view of Figure 2'));

  test('loads papers.json only when the section nears, and hides the map', async ({ page }) => {
    const seen = [];
    page.on('request', (r) => seen.push(new URL(r.url()).pathname));
    await page.goto('./');
    await page.waitForLoadState('networkidle');
    expect(seen.some((p) => p.endsWith('/data/papers.json'))).toBe(false);
    await page.locator('#lanes').scrollIntoViewIfNeeded();
    await expect(page.locator('#timeline details.tl-lane')).toHaveCount(12);
    expect(seen.some((p) => p.endsWith('/data/papers.json'))).toBe(true);
    await expect(page.locator('#map-wrap')).toBeHidden();
    await expect(page.locator('#map g.st')).toHaveCount(0); // the map is never drawn on a phone
  });

  test('a part opens on its 8 most important papers, then shows all', async ({ page }) => {
    await page.goto('./');
    await page.locator('#lanes').scrollIntoViewIfNeeded();
    const lane = page.locator('#timeline details[data-lane="attention"]');
    await lane.locator('summary').click();
    await expect(lane.locator('li.tl-p')).toHaveCount(8);
    const first = lane.locator('li.tl-p a').first();
    await expect(first).toHaveAttribute('href', /^lane\.html\?l=attention#[\w.-]+$/);
    await expect(lane.locator('li.tl-p .tl-fix').first()).not.toBeEmpty();
    const more = lane.locator('button.tl-more');
    const n = Number((await more.textContent()).match(/\d+/)[0]);
    await more.click();
    await expect(lane.locator('li.tl-p')).toHaveCount(n);
    const years = await lane.locator('li.tl-p .tl-y').allTextContents();
    expect([...years].sort()).toEqual(years); // oldest first
  });
});
