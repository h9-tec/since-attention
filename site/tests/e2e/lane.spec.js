import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';

const data = (n) => JSON.parse(readFileSync(new URL(`../../public/data/${n}.json`, import.meta.url), 'utf8'));
const adoption = data('adoption');
const papers = data('papers');
const ready = (page) => page.waitForSelector('main[data-ready]');

test('attention lane shows GQA chart with n labels', async ({ page }) => {
  await page.goto('lane.html?l=attention');
  await ready(page);
  await expect(page.locator('h1')).toHaveText('Attention');
  const chart = page.locator('.adopt[data-field="attention"]');
  await expect(chart).toBeVisible();
  await expect(chart.locator('.series.accent')).toHaveAttribute('data-variant', 'GQA');
  await expect(chart.locator('.legend')).toContainText('grouped-query attention');
  // one n under every year from the first to the last, equal to that year's releases (0 for a year without any)
  const rows = adoption.attention.attention.decoder.year;
  const totals = new Map(rows.map((r) => [Number(r.period), r.total]));
  const years = [...totals.keys()];
  const want = [];
  for (let y = Math.min(...years); y <= Math.max(...years); y++) want.push(String(totals.get(y) ?? 0));
  await expect(chart.locator('text.n')).toHaveText(want);
  await expect(chart.locator('text.todate')).toHaveText('to date');
  // every year with releases has a point on every line, zero-filled
  const withData = years.length;
  const variants = new Set(rows.map((r) => r.variant)).size;
  await expect(chart.locator('.series circle')).toHaveCount(withData * variants);
  // the y axis starts at 0
  await expect(chart.locator('.yaxis text').first()).toHaveText('0%');
});

test('tooltip lists model ids linking to their spec sheets', async ({ page }) => {
  await page.goto('lane.html?l=attention');
  await ready(page);
  const chart = page.locator('.adopt[data-field="attention"]');
  await chart.locator('.hit[data-year="2024"]').click();
  const tip = chart.locator('.tip');
  await expect(tip).toBeVisible();
  const ids = adoption.attention.attention.decoder.year.filter((r) => r.period === '2024').flatMap((r) => r.model_ids);
  await expect(tip).toContainText(`n=${new Set(ids).size}`); // attention is single-label
  await expect(tip.locator('a')).toHaveCount(ids.length);
  await expect(tip.locator(`a[href="model.html?m=${ids[0]}"]`)).toHaveText(ids[0]);
  await page.keyboard.press('Escape');
  await expect(tip).toBeHidden();
});

test('multi-label series are separate lines with the note', async ({ page }) => {
  await page.goto('lane.html?l=block');
  await ready(page);
  const chart = page.locator('.adopt[data-field="layer_mix"]');
  await expect(chart).toContainText('a model can count in several lines');
  expect(await chart.locator('.series').count()).toBeGreaterThan(2);
  await expect(chart.locator('rect.stack, .area')).toHaveCount(0);
  // the block chart leads with the home strip's headline
  await expect(chart.locator('.series.accent')).toHaveCount(1);
  await expect(chart.locator('.series.accent')).toHaveAttribute('data-variant', 'hybrid');
  if (test.info().project.name === 'desktop') await expect(chart.locator('text.dl.accent')).toContainText('hybrid models'); // phones have no direct labels
  await expect(chart.locator('.legend li.accent')).toContainText('hybrid models');
});

test('family toggle switches the charts to encoder models', async ({ page }) => {
  await page.goto('lane.html?l=attention');
  await ready(page);
  const enc = page.getByRole('button', { name: 'encoder', exact: true });
  await expect(page.getByRole('button', { name: 'decoder', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await enc.click();
  await expect(enc).toHaveAttribute('aria-pressed', 'true');
  const rows = adoption.attention.attention.encoder.year;
  const ys = rows.map((r) => Number(r.period));
  const n = Math.max(...ys) - Math.min(...ys) + 1;
  await expect(page.locator('.adopt[data-field="attention"] text.n')).toHaveCount(n);
});

test('training lane shows no chart and the not-visible line', async ({ page }) => {
  await page.goto('lane.html?l=training');
  await ready(page);
  await expect(page.locator('h1')).toHaveText('Training recipe');
  await expect(page.getByText('This part is not visible in config.json; adoption is not charted.')).toBeVisible();
  await expect(page.locator('.adopt, svg.chart')).toHaveCount(0);
  const n = papers.filter((p) => p.lane === 'training' || p.also_lanes.includes('training')).length;
  await expect(page.locator('.story article')).toHaveCount(n);
  await expect(page.locator('#paper-table tbody tr')).toHaveCount(n);
});

test('story groups papers by topic in date order, with also-in marks', async ({ page }) => {
  await page.goto('lane.html?l=block');
  await ready(page);
  const ids = await page.$$eval('.story article', (els) => els.map((e) => e.id));
  const own = papers.filter((p) => p.lane === 'block' || p.also_lanes.includes('block'));
  expect(new Set(ids)).toEqual(new Set(own.map((p) => p.id)));
  const byId = new Map(papers.map((p) => [p.id, p]));
  for (const g of await page.$$eval('.story .topic', (els) => els.map((e) => [...e.querySelectorAll('article')].map((a) => a.id)))) {
    const dates = g.map((id) => byId.get(id).date);
    expect(dates).toEqual([...dates].sort());
    expect(new Set(g.map((id) => byId.get(id).topic)).size).toBe(1);
  }
  const guest = own.find((p) => p.lane !== 'block');
  await expect(page.locator(`#${guest.id} .also`)).toContainText('also in');
});

test('unverified paper shows mark', async ({ page }) => {
  const p = papers.find((x) => x.id === 'tied-embeddings');
  expect(p.verified).toBeNull();
  await page.goto(`lane.html?l=${p.lane}`);
  await ready(page);
  const art = page.locator('#tied-embeddings');
  await expect(art.locator('.unchecked')).toHaveAttribute('aria-label', 'source not machine-checked');
  await art.locator('summary').click();
  await expect(art.locator('.body')).toContainText('Source not machine-checked.');
  await expect(page.locator('#paper-table tr[data-id="tied-embeddings"] .unchecked')).toHaveCount(1);
  const ok = papers.find((x) => x.lane === p.lane && x.verified === true && !/^https?:/.test(x.source));
  await expect(page.locator(`#${ok.id} .unchecked`)).toHaveCount(0);
});

test('verified paper with a web source still shows the mark', async ({ page }) => {
  const p = papers.find((x) => x.id === 'gpt2');
  expect(p.verified).toBe(true);
  expect(p.source).toMatch(/^https:/);
  await page.goto(`lane.html?l=${p.lane}`);
  await ready(page);
  const art = page.locator('#gpt2');
  await expect(art.locator('summary .unchecked')).toHaveCount(1);
  await art.locator('summary').click();
  await expect(art.locator('.body')).toContainText('Source not machine-checked.');
  await expect(page.locator('#paper-table tr[data-id="gpt2"] .unchecked')).toHaveCount(1);
});

test('anchor opens the paper, scrolls it into view and highlights it', async ({ page }) => {
  await page.goto('lane.html?l=attention#gqa');
  await ready(page);
  const art = page.locator('#gqa');
  await expect(art).toHaveClass(/hit/);
  await expect(art.locator('details')).toHaveAttribute('open', '');
  await expect(art).toBeInViewport();
  await expect(art).toContainText('Ainslie et al.');
});

test('papers table sorts by name and date', async ({ page }) => {
  await page.goto('lane.html?l=ffn');
  await ready(page);
  const names = () => page.$$eval('#paper-table tbody tr', (rs) => rs.map((r) => r.dataset.name));
  const dates = () => page.$$eval('#paper-table tbody tr', (rs) => rs.map((r) => r.dataset.date));
  let d = await dates();
  expect(d).toEqual([...d].sort());
  await page.getByRole('button', { name: 'Name', exact: true }).click();
  const n = await names();
  expect(n).toEqual([...n].sort((a, b) => a.localeCompare(b)));
  await page.getByRole('button', { name: 'Date', exact: true }).click();
  d = await dates();
  expect(d).toEqual([...d].sort());
  await page.getByRole('button', { name: 'Date', exact: true }).click();
  d = await dates();
  expect(d).toEqual([...d].sort().reverse());
});

test('bibtex copy puts entry on clipboard', async ({ page, context, baseURL }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin: new URL(baseURL).origin });
  await page.goto('lane.html?l=attention');
  await ready(page);
  const gqa = papers.find((x) => x.id === 'gqa');
  const btn = page.locator('#paper-table tr[data-id="gqa"] button.bib');
  await btn.click();
  await expect(btn).toHaveText('Copied');
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(gqa.bibtex);
});

test('unknown lane shows not found', async ({ page }) => {
  await page.goto('lane.html?l=zzz');
  await ready(page);
  await expect(page.locator('h1')).toHaveText('Part not found');
  await expect(page.locator('main')).toContainText('zzz');
  await expect(page.locator('main a[href="./"]')).toHaveCount(1);
  await expect(page.locator('main a[href="lane.html?l=attention"]')).toHaveCount(1);
});

test('lane pages have no console errors and no sideways scroll', async ({ page }) => {
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(String(e)));
  for (const l of data('lanes').lanes.map((x) => x.id)) {
    await page.goto(`lane.html?l=${l}`);
    await ready(page);
    const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(over, l).toBeLessThanOrEqual(0);
  }
  expect(errors).toEqual([]);
});

test('lane.html with no part lists every part instead of opening one', async ({ page }) => {
  await page.goto('lane.html');
  await expect(page.locator('#lane[data-ready]')).toBeAttached();
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Parts of the block');
  await expect(page.locator('.parts-index li')).toHaveCount(12);
  await expect(page.locator('.parts-index a').first()).toHaveAttribute('href', /lane\.html\?l=/);
});
