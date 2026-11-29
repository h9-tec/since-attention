import { readFileSync } from 'node:fs';
import { test, expect } from '@playwright/test';

const raw = JSON.parse(readFileSync(new URL('../../public/data/reported.json', import.meta.url)));
const reported = raw.claims ?? raw;

test('every claim has a source link', async ({ page }) => {
  const chartRequests = [];
  page.on('request', (request) => {
    if (new URL(request.url()).pathname.endsWith('/adoption.json')) chartRequests.push(request.url());
  });
  await page.goto('./closed.html');

  await expect(page.getByRole('table')).toHaveCount(Object.keys(reported).length);
  for (const [id, claims] of Object.entries(reported)) {
    const rows = page.locator(`section[id="${id}"] tbody tr`);
    await expect(rows).toHaveCount(claims.length);
    const links = await rows.evaluateAll((elements) => elements.map((row) => (
      Array.from(row.querySelectorAll('a'), (a) => a.getAttribute('href'))
    )));
    expect(links, id).toEqual(claims.map((claim) => [claim.source_url]));
  }
  await expect(page.getByRole('heading', { name: 'GPT-4o', exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Gemini 1.5', exact: true })).toBeVisible();
  expect(chartRequests).toEqual([]);
});

test('speculative claims are greyed', async ({ page }) => {
  await page.goto('./closed.html');
  const rows = page.locator('tbody tr');
  const speculative = rows.filter({ hasText: /\bspeculative\b/ });
  const count = Object.values(reported).flat().filter((claim) => claim.confidence === 'speculative').length;
  await expect(speculative).toHaveCount(count);

  const confirmed = rows.filter({ hasText: /\bconfirmed\b/ }).first();
  const confirmedColor = await confirmed.getByRole('rowheader').evaluate((el) => getComputedStyle(el).color);
  const mutedColor = await confirmed.locator('.claim-source-meta').evaluate((el) => getComputedStyle(el).color);
  expect(mutedColor).not.toBe(confirmedColor);
  for (const row of await speculative.all()) {
    const badge = row.getByText('speculative', { exact: true });
    await expect(badge).toBeVisible();
    await expect(badge).toHaveCSS('background-image', /repeating-linear-gradient\(/);
    await expect(row.getByRole('rowheader')).toHaveCSS('color', mutedColor);
  }
});

test.describe('without JavaScript', () => {
  test.use({ javaScriptEnabled: false });

  test('page states claims are not in charts', async ({ page }) => {
    await page.goto('./closed.html');
    await expect(page.getByText('Reported, not measured: these claims never enter the adoption charts.', { exact: true })).toBeVisible();
  });
});

test('dates say when they are the model release, and vendor repos read as such', async ({ page }) => {
  await page.goto('./closed.html');
  await expect(page.locator('thead').first().getByRole('columnheader', { name: 'Date' })).toBeVisible();
  const fallback = Object.values(reported).flat().filter((c) => c.date_basis === 'model-release').length;
  expect(fallback).toBeGreaterThan(0);
  await expect(page.locator('.claim-date-basis')).toHaveCount(fallback);
  const tik = page.locator('section[id="gpt-4"] tr', { has: page.locator('a[href="https://github.com/openai/tiktoken"]') });
  await expect(tik).toContainText('vendor repository');
});
