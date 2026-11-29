import { test, expect } from '@playwright/test';

test('rising and fading lists show n on every bar', async ({ page }) => {
  await page.goto('./trends.html');
  for (const id of ['#rising', '#fading']) {
    const bars = page.locator(`${id} li.trend`);
    expect(await bars.count()).toBeGreaterThan(0);
    for (const bar of await bars.all()) {
      await expect(bar.locator('.db-before .db-n')).toHaveText(/^n=\d+$/);
      await expect(bar.locator('.db-now .db-n')).toHaveText(/^n=\d+$/);
    }
  }
  await expect(page.locator('#fading')).toContainText('hybrid models are rising');
});

test('the page says how small the windows are', async ({ page }) => {
  await page.goto('./trends.html');
  const m = page.locator('#method');
  await expect(m).toContainText('about 20 releases');
  await expect(m).toContainText('indicative');
});

test('analysis, thin list and newest papers are there', async ({ page }) => {
  await page.goto('./trends.html');
  const n = await page.locator('#analysis article').count();
  expect(n).toBeGreaterThanOrEqual(4);
  expect(n).toBeLessThanOrEqual(6);
  // each reading folds under its title; opening it shows the text and its paper links
  const essay = page.locator('#analysis article').first();
  await expect(essay.locator('p').first()).toBeHidden();
  await essay.locator('summary').click();
  await expect(essay.locator('a[href^="lane.html?l="]').first()).toBeVisible();
  expect(await page.locator('#thin tbody tr').count()).toBeGreaterThan(0);
  await page.locator('#papers summary').first().click();
  const first = page.locator('#papers a[href*="#"]').first();
  await expect(first).toBeVisible();
  await expect(first).toHaveAttribute('href', /^lane\.html\?l=[a-z]+#[a-z0-9-]+$/);
  await expect(page.locator('#papers .unchecked').first()).toHaveText('source not machine-checked');
});

test('reads without JavaScript', async ({ browser }) => {
  const ctx = await browser.newContext({ javaScriptEnabled: false });
  const page = await ctx.newPage();
  await page.goto('./trends.html');
  expect(await page.locator('#rising li.trend').count()).toBeGreaterThan(0);
  expect(await page.locator('#analysis article').count()).toBeGreaterThanOrEqual(4);
  await ctx.close();
});

test('no console errors and no sideways scroll', async ({ page }) => {
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto('./trends.html');
  await page.waitForLoadState('networkidle');
  expect(errors).toEqual([]);
  const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(over).toBeLessThanOrEqual(0);
});
