const wait = (ms) => new Promise(resolve => window.setTimeout(resolve, ms));

export class DebugPanel {
  constructor({ panelId = 'debug-panel', getSnapshot = null } = {}) {
    this.panel = document.getElementById(panelId);
    this.token = 0;
    this.booting = false;
    this.getSnapshot = typeof getSnapshot === 'function' ? getSnapshot : null;
  }

  setSnapshotProvider(getSnapshot) {
    this.getSnapshot = typeof getSnapshot === 'function' ? getSnapshot : null;
  }

  isOpen() {
    return Boolean(this.panel) && !this.panel.classList.contains('collapsed');
  }

  toggle() {
    if (!this.panel) return;
    if (this.isOpen()) this.close();
    else this.open();
  }

  open() {
    if (!this.panel) return;
    this.panel.classList.remove('collapsed');
    this.runBoot();
  }

  close() {
    if (!this.panel) return;
    this.token += 1;
    this.booting = false;
    this.panel.classList.remove('debug-opening');
    this.panel.classList.add('collapsed');
  }

  async runBoot() {
    if (!this.panel) return;
    const token = ++this.token;
    this.booting = true;
    this.panel.classList.add('debug-opening');

    const sections = this.buildSections();
    for (const section of sections) {
      if (section.titleEl) section.titleEl.textContent = '';
      if (section.bodyEl) section.bodyEl.textContent = '';
    }

    // Titles boot together first so the four monitor modules feel like they are
    // powering on in parallel instead of being printed as one long stream.
    await typeParallel(sections.map(section => ({
      element: section.titleEl,
      text: section.title,
    })), 24, () => this.isValid(token));
    if (!this.isValid(token)) return;

    await wait(55);
    if (!this.isValid(token)) return;

    // Body text also types in parallel: DEVELOPER / YOU / BOT / SETTINGS advance one glyph
    // per shared tick, which gives the simultaneous diagnostic-stream feel.
    await typeParallel(sections.map(section => ({
      element: section.bodyEl,
      text: section.body,
    })), 13, () => this.isValid(token));

    if (!this.isValid(token)) return;
    this.booting = false;
    this.panel.classList.remove('debug-opening');
  }

  buildSections() {
    const snapshot = this.getSnapshot ? this.getSnapshot() : null;
    return [
      {
        titleEl: document.getElementById('debug-title-developer'),
        bodyEl: document.getElementById('debug-developer'),
        title: 'DEVELOPER',
        body: snapshot?.developer || 'PERFORMANCE\nFPS: --\nFRAME: --\nBG: --\n\nATTACK: --\n\nOBJECTS\nBG BLOCKS: --\nPARTICLES: --\nTRAILS: --',
      },
      {
        titleEl: document.getElementById('debug-title-you'),
        bodyEl: document.getElementById('debug-you'),
        title: 'YOU',
        body: snapshot?.you || 'PPS: --\nPieces: --\nCombo: --\nB2B: --\nLast Attack: --\nPending: --\nQueue: []\nDead: --',
      },
      {
        titleEl: document.getElementById('debug-title-ai'),
        bodyEl: document.getElementById('debug-ai'),
        title: 'BOT',
        body: snapshot?.ai || 'PPS: --\nPieces: --\nCombo: --\nB2B: --\nLast Attack: --\nPending: --\nQueue: []\nDead: --',
      },
      {
        titleEl: document.getElementById('debug-title-settings'),
        bodyEl: document.getElementById('debug-settings'),
        title: 'SETTINGS',
        body: snapshot?.settings || 'DAS: --\nARR: --\nSDF: --\nGravity: --\nAI PPS Limit: --',
      },
    ];
  }

  isValid(token) {
    return token === this.token && this.isOpen();
  }
}

async function typeParallel(items, delayMs, shouldContinue) {
  const normalized = items
    .filter(item => item.element)
    .map(item => ({ ...item, text: String(item.text || '') }));

  normalized.forEach(item => { item.element.textContent = ''; });
  const maxLength = normalized.reduce((max, item) => Math.max(max, item.text.length), 0);
  for (let index = 0; index < maxLength; index += 1) {
    if (!shouldContinue()) return;
    for (const item of normalized) {
      if (index < item.text.length) item.element.textContent += item.text[index];
    }
    await wait(delayMs);
  }
}
