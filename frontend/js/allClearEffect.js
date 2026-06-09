import { getEffectsQuality } from './effectsQuality.js';
import { effectsCanvas } from './effectsCanvas.js';

const ALL_CLEAR_QUALITY = {
  ultra: { gridCells: 200, particles: 44, fullBurst: true, label: 'ultra' },
  high: { gridCells: 96, particles: 22, fullBurst: true, label: 'high' },
  medium: { gridCells: 48, particles: 10, fullBurst: false, label: 'medium' },
  low: { gridCells: 18, particles: 0, fullBurst: false, label: 'low' },
  off: { gridCells: 0, particles: 0, fullBurst: false, label: 'off' },
};

export class AllClearEffect {
  constructor({ rootId = 'all-clear-effect' } = {}) {
    this.root = document.getElementById(rootId);
    this.hideTimer = null;
    this.lockTimer = null;
    this.particleTimer = null;
    this.graphics = { effectsQuality: 'high' };
    this.lastTriggerAt = 0;
  }

  applyGraphics(graphics = {}) {
    this.graphics = { ...this.graphics, ...graphics };
  }

  getQualityConfig() {
    const quality = getEffectsQuality(this.graphics);
    return ALL_CLEAR_QUALITY[quality.level] || ALL_CLEAR_QUALITY.high;
  }

  trigger(targetId = 'player-board') {
    if (!this.root) return;
    const q = this.getQualityConfig();
    const now = performance.now();

    // ALL CLEAR can happen close to attack / garbage effects. Keep the visual,
    // but avoid stacking expensive restart work multiple times in the same frame burst.
    if (now - this.lastTriggerAt < 120) return;
    this.lastTriggerAt = now;

    window.clearTimeout(this.hideTimer);
    window.clearTimeout(this.lockTimer);
    window.clearTimeout(this.particleTimer);

    this.positionOnBoard(targetId);
    this.root.classList.remove('is-active', 'is-hiding', 'quality-ultra', 'quality-high', 'quality-medium', 'quality-low', 'quality-off');
    this.root.classList.add(`quality-${q.label}`);
    this.clearDynamicNodes();
    this.ensureStaticNodes(q);
    this.buildPurgeGrid(q);

    // Force reflow only when the effect was already visible. This avoids a major
    // layout flush on the common case where ALL CLEAR starts from hidden state.
    const wasVisible = !this.root.classList.contains('hidden');
    if (wasVisible) void this.root.offsetWidth;

    this.root.classList.remove('hidden');
    this.root.classList.add('is-active');
    const boardRect = this.getBoardEffectRect(targetId);
    effectsCanvas.playAllClear({ rect: boardRect, graphics: this.graphics, config: q });

    this.lockTimer = window.setTimeout(() => {
      this.root?.classList.add('is-hiding');
    }, q.fullBurst ? 1120 : 820);

    this.hideTimer = window.setTimeout(() => {
      this.root?.classList.remove('is-active', 'is-hiding');
      this.root?.classList.add('hidden');
      this.clearDynamicNodes();
    }, q.fullBurst ? 1480 : 1080);
  }

  ensureStaticNodes(q = this.getQualityConfig()) {
    if (!this.root) return;
    if (!this.root.querySelector('.all-clear-effect__purge-grid')) {
      const grid = document.createElement('div');
      grid.className = 'all-clear-effect__purge-grid';
      this.root.appendChild(grid);
    }
    if (!this.root.querySelector('.all-clear-effect__burst')) {
      const burst = document.createElement('div');
      burst.className = 'all-clear-effect__burst';
      this.root.appendChild(burst);
    }
    if (!this.root.querySelector('.all-clear-effect__shine')) {
      const shine = document.createElement('div');
      shine.className = 'all-clear-effect__shine';
      this.root.appendChild(shine);
    }
    if (!this.root.querySelector('.all-clear-effect__text')) {
      const text = document.createElement('div');
      text.className = 'all-clear-effect__text';
      text.innerHTML = '<span>ALL</span><span>CLEAR</span>';
      this.root.appendChild(text);
    }
    if (q.fullBurst && !this.root.querySelector('.all-clear-effect__core')) {
      const core = document.createElement('div');
      core.className = 'all-clear-effect__core';
      this.root.appendChild(core);
    }
    if (q.fullBurst && !this.root.querySelector('.all-clear-effect__beam')) {
      const beam = document.createElement('div');
      beam.className = 'all-clear-effect__beam';
      this.root.appendChild(beam);
    }
  }

  clearDynamicNodes() {
    if (!this.root) return;
    // Phase 1 performance rewrite: grid cells and particles are drawn on
    // effectsCanvas instead of being created as many DOM nodes.
    this.root.querySelectorAll('.all-clear-effect__particle').forEach((node) => node.remove());
    const grid = this.root.querySelector('.all-clear-effect__purge-grid');
    if (grid) grid.replaceChildren();
    effectsCanvas.clearAllClear();
  }


  buildPurgeGrid() {
    // DOM grid intentionally disabled. The purge grid is now rendered by canvas.
  }


  spawnParticles() {
    // DOM particles intentionally disabled. Particles are now rendered by canvas.
  }


  getBoardEffectRect(targetId) {
    const target = document.getElementById(targetId) || document.getElementById('player-board');
    if (!target) return null;
    const rect = target.getBoundingClientRect();
    const spawnRowsRatio = 3 / 23;
    const top = rect.top + rect.height * spawnRowsRatio;
    const height = rect.height * (20 / 23);
    return { left: rect.left, top, width: rect.width, height, right: rect.left + rect.width, bottom: top + height };
  }

  positionOnBoard(targetId) {
    const target = document.getElementById(targetId) || document.getElementById('player-board');
    if (!target) return;
    const rect = target.getBoundingClientRect();
    const spawnRowsRatio = 3 / 23;
    const top = rect.top + rect.height * spawnRowsRatio;
    const height = rect.height * (20 / 23);
    this.root.style.left = `${rect.left}px`;
    this.root.style.top = `${top}px`;
    this.root.style.width = `${rect.width}px`;
    this.root.style.height = `${height}px`;
  }
}
