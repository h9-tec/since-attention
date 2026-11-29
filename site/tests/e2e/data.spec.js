import { test, expect } from '@playwright/test';

test.use({ javaScriptEnabled: false });

test('all download links resolve (200)', async ({ page, request }) => {
  await page.goto('./data.html');
  const downloads = await page.locator('main a[download]').evaluateAll((links) =>
    links.map((link) => link.getAttribute('href')).sort());
  expect(downloads).toEqual([
    'adoption.csv', 'adoption.json', 'lanes.json', 'meta.json', 'papers.bib', 'papers.csv',
    'papers.json', 'reference.json', 'reported.json', 'shipped.csv', 'shipped.json', 'trends.json',
  ].map((name) => `data/${name}`));

  for (const href of downloads) {
    const response = await request.get(href);
    expect(response.status(), href).toBe(200);
    expect(response.headers()['content-type'], href).not.toContain('text/html');
  }
});

test('limitations list mentions gated models', async ({ page }) => {
  await page.goto('./data.html');
  const limitations = page.getByRole('region', { name: 'Known limitations' });
  await expect(limitations.getByRole('listitem').filter({ hasText: /gated models/i })).toBeVisible();
});
