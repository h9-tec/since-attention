// Phone legibility: on real phone profiles every visible piece of text must render at 13.5 CSS px
// or more (the design target is 14). Rendered size = computed font-size x the scale of any SVG
// (or CSS transform) it sits in, so a 15px label in a viewBox drawn at 0.6 scale counts as 9px.
// Covers HTML text, SVG <text>/<tspan>, figure labels, chart and map labels, footnote marks, tags
// and table cells. The only exemptions are decorative, aria-hidden elements named in ALLOW.
import { test, expect, devices } from '@playwright/test';

const MIN = 13.5;
// decorative, aria-hidden only: [selector, why]
const ALLOW = [];

const strip = ({ defaultBrowserType, ...d }) => d; // this suite runs on the chromium install
const PHONES = [
  ['iPhone 13', strip(devices['iPhone 13'])],
  ['Pixel 5', strip(devices['Pixel 5'])],
  ['Android 360', { viewport: { width: 360, height: 780 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true, userAgent: devices['Pixel 5'].userAgent }],
];
const PAGES = [
  ['home 2017', './', null],
  ['home 2017 encoder', './', 'enc'],
  ['home 2026', './', 2026],
  ['lane attention', 'lane.html?l=attention', null],
  ['model qwen-3-5', 'model.html?m=qwen-3-5', null],
  ['closed', 'closed.html', null],
  ['trends', 'trends.html', null],
  ['data', 'data.html', null],
];

async function measure(page, allow) {
  return page.evaluate(({ allow }) => {
    const out = [];
    const isHidden = (el) => {
      for (let e = el; e && e.nodeType === 1; e = e.parentElement) {
        const s = getComputedStyle(e);
        if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) === 0) return true;
      }
      // the body of a closed <details> is not rendered (its range has no box); checked below
      return false;
    };
    const srOnly = (el) => {
      for (let e = el; e && e.nodeType === 1; e = e.parentElement) {
        const s = getComputedStyle(e);
        if (s.clipPath === 'inset(50%)' || (s.position === 'absolute' && e.getBoundingClientRect().width <= 1)) return true;
      }
      return false;
    };
    const allowed = (el) => el.closest('[aria-hidden="true"]') && allow.some((sel) => el.closest(sel));
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const seen = new Set();
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      if (!n.textContent.trim()) continue;
      const el = n.parentElement;
      if (!el || seen.has(el) || el.closest('script, style, noscript, title, desc, option')) continue;
      seen.add(el);
      if (isHidden(el) || srOnly(el) || allowed(el)) continue;
      const range = document.createRange(); range.selectNodeContents(n);
      const r = range.getBoundingClientRect();
      if (r.width < 1 || r.height < 1) continue;
      let fs = parseFloat(getComputedStyle(el).fontSize);
      let scale = 1;
      const svgText = el.closest('text');
      if (svgText && svgText.getScreenCTM) {
        const m = svgText.getScreenCTM();
        scale = Math.hypot(m.a, m.b); // includes viewBox scaling and SVG transforms
      } else {
        // CSS transforms (e.g. scale()) on ancestors
        for (let e = el; e && e !== document.body; e = e.parentElement) {
          const t = getComputedStyle(e).transform;
          if (t && t !== 'none') { const m = new DOMMatrix(t); scale *= Math.hypot(m.a, m.b); }
        }
      }
      const px = fs * scale;
      out.push({ px: Math.round(px * 100) / 100, text: n.textContent.trim().slice(0, 40), sel: `${el.tagName.toLowerCase()}${el.id ? '#' + el.id : ''}${(el.className?.baseVal ?? el.className) ? '.' + String(el.className?.baseVal ?? el.className).trim().split(/\s+/).join('.') : ''}`, svg: !!svgText, h: Math.round(r.height * 10) / 10 });
    }
    return out;
  }, { allow });
}

for (const [dev, use] of PHONES) {
  test.describe(dev, () => {
    test.use(use);
    for (const [name, url, year] of PAGES) {
      test(`${name} text is at least ${MIN}px`, async ({ page }, info) => {
        test.skip(info.project.name !== 'phone', 'device profiles set their own viewport; run once');
        await page.emulateMedia({ reducedMotion: 'reduce' });
        await page.goto(url);
        await page.waitForLoadState('networkidle');
        await page.evaluate(() => document.fonts.ready);
        if (url === './') await page.waitForFunction(() => typeof window.__setYear === 'function');
        if (year === 'enc') {
          // 2017 on a phone draws one tower; the toggle swaps in the encoder
          await expect(page.locator('#tower-ctl')).toBeVisible();
          await page.click('#tower-ctl button[data-tower="enc"]');
          await expect(page.locator('#block g.row[data-key="e-attn"]')).toHaveCount(1);
          await expect(page.locator('#block g.row[data-key="d-attn"]')).toHaveCount(0);
        } else if (year) {
          await page.evaluate((y) => window.__setYear(y), year);
          await expect(page.locator('#tower-ctl')).toBeHidden(); // decoder-only years have one tower
        }
        // lazy sections draw when scrolled into view
        await page.evaluate(async () => {
          for (let y = 0; y < document.body.scrollHeight; y += 500) { window.scrollTo(0, y); await new Promise((r) => setTimeout(r, 50)); }
          window.scrollTo(0, 0);
        });
        await page.waitForLoadState('networkidle');
        await page.waitForTimeout(500);
        if (url === './') {
          // Figure 1 draws at 1:1 on phones: its viewBox is as wide as the SVG's pixels
          const scale = await page.$eval('#block', (svg) => svg.getBoundingClientRect().width / svg.viewBox.baseVal.width);
          expect(scale).toBeCloseTo(1, 1);
        }
        const items = await measure(page, ALLOW.map(([s]) => s));
        expect(items.length, 'found text to measure').toBeGreaterThan(5);
        const small = items.filter((i) => i.px < MIN);
        const min = items.reduce((a, b) => (b.px < a.px ? b : a));
        info.annotations.push({ type: 'smallest', description: `${min.px}px "${min.text}" ${min.sel}` });
        console.log(`[${dev}] ${name}: smallest ${min.px}px "${min.text}" (${min.sel})`);
        const report = [...new Map(small.map((s) => [`${s.sel}|${s.px}`, s])).values()].slice(0, 25)
          .map((s) => `${s.px}px ${s.svg ? 'svg ' : ''}${s.sel} "${s.text}"`).join('\n');
        expect(small.length, `text under ${MIN}px:\n${report}`).toBe(0);
      });
    }
  });
}
