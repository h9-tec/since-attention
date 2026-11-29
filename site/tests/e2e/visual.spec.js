// Visual and accessibility pass: every page, both themes, at the two project viewports
// (desktop 1440x900 and phone 390x844 come from playwright.config.js projects).
// Checks: no horizontal overflow, 0 serious/critical axe violations, a visible focus indicator on the
// first 15 Tab stops, no console errors. Screenshots land in test-results/visual/ (gitignored).
import { test, expect } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

const LANES = ['positional', 'attention', 'normalization', 'ffn', 'block', 'context', 'tokenization', 'training', 'kernels', 'posttraining', 'multimodal', 'data', 'zzz'];
const MODELS = ['llama-2', 'qwen-3-5', 'deepseek-v3', 'falcon-h1', 'nemotron-3', 'gpt-4', 'llama-3-1'];
const PAGES = [
  ['home', './'],
  ['lane-index', 'lane.html'],
  ...LANES.map((l) => [`lane-${l}`, `lane.html?l=${l}`]),
  ['model-index', 'model.html'],
  ...MODELS.map((m) => [`model-${m}`, `model.html?m=${m}`]),
  ['model-compare', 'model.html?m=llama-2&vs=qwen-3-5'],
  ['closed', 'closed.html'],
  ['trends', 'trends.html'],
  ['data', 'data.html'],
];

// Focus is visible when the focused element (or its own focus ring) differs from its unfocused look:
// an outline wider than 0, a box-shadow, or a changed border/background.
async function focusVisible(page) {
  return page.evaluate(() => {
    const el = document.activeElement;
    if (!el || el === document.body) return { ok: true, skip: true };
    const s = getComputedStyle(el);
    const outline = s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0;
    const shadow = s.boxShadow && s.boxShadow !== 'none';
    const desc = `${el.tagName.toLowerCase()}${el.id ? '#' + el.id : ''}${el.className && typeof el.className === 'string' ? '.' + el.className.split(' ')[0] : ''} "${(el.textContent || '').trim().slice(0, 30)}"`;
    return { ok: outline || shadow, desc };
  });
}

for (const scheme of ['light', 'dark']) {
  for (const [name, url] of PAGES) {
    test(`visual ${name} ${scheme}`, async ({ page }, info) => {
      const errors = [];
      page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
      page.on('pageerror', (e) => errors.push(String(e)));
      await page.emulateMedia({ colorScheme: scheme, reducedMotion: 'reduce' });
      // paper is the default whatever the system says; blackboard is the reader's stored choice
      if (scheme === 'dark') await page.addInitScript(() => { try { localStorage.setItem('te-mode', 'dark'); } catch (e) { /* no storage */ } });
      await page.goto(url);
      await page.waitForLoadState('networkidle');
      await page.evaluate(() => document.fonts.ready);
      // lazy sections (the home map) draw when scrolled into view
      await page.evaluate(async () => {
        for (let y = 0; y < document.body.scrollHeight; y += 600) { window.scrollTo(0, y); await new Promise((r) => setTimeout(r, 40)); }
        window.scrollTo(0, 0);
      });
      await page.waitForTimeout(400);

      const overflow = await page.evaluate(() => {
        const w = document.documentElement.clientWidth;
        const sw = document.documentElement.scrollWidth;
        const off = [...document.querySelectorAll('body *')]
          .filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.right > w + 1 && getComputedStyle(e).position !== 'fixed' && !e.closest('[data-scroll], .scroll-x, .table-wrap, pre'); })
          .slice(0, 5).map((e) => `${e.tagName.toLowerCase()}.${e.className?.baseVal ?? e.className}`);
        return { w, sw, off };
      });
      expect(overflow.sw, `horizontal overflow: ${overflow.off.join(', ')}`).toBeLessThanOrEqual(overflow.w);

      await page.screenshot({ path: `test-results/visual/${name}-${info.project.name}-${scheme}.png`, fullPage: true });

      const axe = await new AxeBuilder({ page }).analyze();
      const bad = axe.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
      const summary = bad.map((v) => `${v.id} (${v.impact}): ${v.nodes.slice(0, 3).map((n) => n.target.join(' ')).join(' | ')}`);
      expect(summary, 'axe serious/critical violations').toEqual([]);

      {
        const missing = [];
        await page.evaluate(() => { document.activeElement?.blur(); window.scrollTo(0, 0); });
        for (let i = 0; i < 15; i++) {
          await page.keyboard.press('Tab');
          const r = await focusVisible(page);
          if (!r.ok) missing.push(r.desc);
        }
        expect(missing, 'Tab stops without a visible focus indicator').toEqual([]);
      }

      expect(errors, 'console errors').toEqual([]);
    });
  }
}
