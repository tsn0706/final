const TARGETS = [
  'player-board', 'ai-board',
  'player-hold', 'ai-hold',
  'player-next', 'ai-next',
  'player-garbage-meter', 'ai-garbage-meter'
];

export class RoundStartEffect {
  constructor({ duration = 820, goDuration = 340 } = {}) {
    this.duration = duration;
    this.goDuration = goDuration;
    this.root = document.createElement('div');
    this.root.className = 'round-start-effect hidden';
    this.root.setAttribute('aria-hidden', 'true');
    document.body.appendChild(this.root);
    this.timerIds = [];
    this.rafId = null;
    this.running = false;
  }

  clear() {
    for (const id of this.timerIds) clearTimeout(id);
    this.timerIds = [];
    this.rafId = null;
    this.running = false;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = null;
    this.root.classList.add('hidden');
    this.root.classList.remove('round-start-effect--go');
    this.root.replaceChildren();
  }

  schedule(fn, delay) {
    const id = setTimeout(fn, delay);
    this.timerIds.push(id);
    return id;
  }

  play({ onProgress = null, onScanComplete = null, onDone = null } = {}) {
    this.clear();
    this.running = true;
    this.root.classList.remove('hidden');

    const targets = TARGETS
      .map((id) => document.getElementById(id))
      .filter(Boolean);

    for (const el of targets) this.addScanForElement(el);

    const startedAt = performance.now();
    const tick = (now) => {
      if (!this.running) return;
      const progress = Math.max(0, Math.min(1, (now - startedAt) / this.duration));
      if (typeof onProgress === 'function') onProgress(progress);
      if (progress < 1) this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);

    this.schedule(() => {
      if (!this.running) return;
      if (typeof onScanComplete === 'function') onScanComplete();
      // GO is drawn inside each board by Renderer after the scan completes.
      // Do not add a global GO overlay here; otherwise it can flash immediately on the next round.
    }, this.duration);

    this.schedule(() => {
      if (!this.running) return;
      if (typeof onDone === 'function') onDone();
      this.clear();
    }, this.duration + this.goDuration);
  }

  addScanForElement(el) {
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const scan = document.createElement('div');
    scan.className = 'round-start-scan';
    scan.style.left = `${r.left}px`;
    scan.style.top = `${r.top}px`;
    scan.style.width = `${r.width}px`;
    scan.style.height = `${r.height}px`;
    scan.style.setProperty('--round-start-duration', `${this.duration}ms`);
    this.root.appendChild(scan);
  }
}
