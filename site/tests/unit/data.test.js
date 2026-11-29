import { describe, it, expect, vi, beforeEach } from 'vitest';
import { loadData, laneById, paperById, modelById, _resetCache } from '../../src/lib/data.js';

const files = {
  'lanes': { lanes: [{ id: 'attention', name: 'Attention' }], labels: {} },
  'papers': [{ id: 'mha', lane: 'attention', name: 'Multi-head attention' }],
  'shipped': { records: [{ release: { id: 'llama-2' }, access: 'ok' }] },
};

beforeEach(() => {
  _resetCache();
  globalThis.fetch = vi.fn(async (url) => {
    const name = String(url).match(/data\/(.+)\.json$/)?.[1];
    if (!(name in files)) return { ok: false, status: 404, json: async () => ({}) };
    return { ok: true, status: 200, json: async () => files[name] };
  });
});

describe('data', () => {
  it('fetches ./data/<name>.json once and caches it', async () => {
    const a = await loadData('lanes');
    const b = await loadData('lanes');
    expect(a).toBe(b);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch.mock.calls[0][0]).toBe('./data/lanes.json');
  });

  it('rejects on a missing file', async () => {
    await expect(loadData('nope')).rejects.toThrow(/nope\.json: 404/);
  });

  it('lookups return the row or null', async () => {
    expect((await laneById('attention')).name).toBe('Attention');
    expect(await laneById('zzz')).toBeNull();
    expect((await paperById('mha')).lane).toBe('attention');
    expect(await paperById('zzz')).toBeNull();
    expect((await modelById('llama-2')).access).toBe('ok');
    expect(await modelById('zzz')).toBeNull();
  });
});
