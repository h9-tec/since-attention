const modelNames = new Map([
  ['gemini-1-5', 'Gemini 1.5'],
  ['gemini-2-5', 'Gemini 2.5'],
  ['gpt-3', 'GPT-3'],
  ['gpt-4', 'GPT-4'],
  ['gpt-4o', 'GPT-4o'],
  ['gpt-5', 'GPT-5'],
  ['megatron-lm', 'Megatron-LM'],
  ['mt-nlg', 'MT-NLG'],
  ['o1', 'o1'],
  ['palm', 'PaLM'],
  ['palm-2', 'PaLM 2'],
]);

function sourceLink(url, escapeHtml) {
  try {
    const { protocol, hostname } = new URL(url);
    if (protocol === 'https:' || protocol === 'http:') {
      return `<a href="${escapeHtml(url)}">${escapeHtml(hostname.replace(/^www\./, ''))}</a>`;
    }
  } catch {
    // A missing or invalid source cannot be linked.
  }
  return 'unknown';
}

function claimRow(claim, escapeHtml) {
  const text = (value) => escapeHtml(value?.trim() || 'unknown');
  return `<tr data-confidence="${text(claim.confidence)}">
    <th scope="row">${text(claim.field)}</th>
    <td>${text(claim.value)} <span class="claim-confidence">${text(claim.confidence?.replaceAll('-', ' '))}</span></td>
    <td>${sourceLink(claim.source_url, escapeHtml)}
      <span class="claim-source-meta">${text(claim.source_type?.replaceAll('-', ' '))} · <span class="num">${text(claim.date)}</span></span>
    </td>
  </tr>`;
}

// Built from reported.json so the claims and their citations are readable without JavaScript.
export function renderClosedModels(reported, escapeHtml) {
  if (!reported) return '<p>Reported claims have not been exported.</p>';
  const entries = Object.entries(reported);
  if (!entries.length) return '<p>No closed-model claims were exported.</p>';

  return entries.map(([id, claims]) => {
    const name = modelNames.get(id) ?? id.replaceAll('-', ' ').replace(/^./, (first) => first.toUpperCase());
    const anchor = escapeHtml(id);
    return `<section class="reported-model" id="${anchor}">
  <h2 id="${anchor}-name">${escapeHtml(name)}</h2>
  <table class="claim-table" aria-labelledby="${anchor}-name">
    <thead><tr><th scope="col">Field</th><th scope="col">Reported value</th><th scope="col">Source</th></tr></thead>
    <tbody>${claims.map((claim) => claimRow(claim, escapeHtml)).join('\n')}</tbody>
  </table>
</section>`;
  }).join('\n');
}
