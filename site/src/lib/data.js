// Loads the JSON files written by `evo export-site` (contract: evo/export.py docstring).
const cache = new Map();

export function loadData(name) {
  if (!cache.has(name)) {
    const p = fetch(`./data/${name}.json`).then((r) => {
      if (!r.ok) throw new Error(`${name}.json: ${r.status}`);
      return r.json();
    });
    p.catch(() => cache.delete(name)); // a failed fetch can be retried
    cache.set(name, p);
  }
  return cache.get(name);
}

export function _resetCache() { cache.clear(); }

export async function laneById(id) {
  const { lanes } = await loadData('lanes');
  return lanes.find((l) => l.id === id) ?? null;
}

export async function paperById(id) {
  const papers = await loadData('papers');
  return papers.find((p) => p.id === id) ?? null;
}

/** A shipped (open) release row from shipped.json, or null. */
export async function modelById(id) {
  const { records } = await loadData('shipped');
  return records.find((r) => r.release.id === id) ?? null;
}
