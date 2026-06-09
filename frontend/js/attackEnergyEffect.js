import { getEffectsQuality } from './effectsQuality.js';
import { effectsCanvas } from './effectsCanvas.js';

function rectOf(el) {
  return el ? el.getBoundingClientRect() : null;
}

export class AttackEnergyEffect {
  constructor() {
    this.graphics = { effectsQuality: 'high' };
    this.lastPlayAt = 0;
    this.rectCache = null;
    this.rectCacheAt = 0;
  }

  clear() {
    this.graphics = { effectsQuality: 'high' };
  }

  getBoardRects(source, target) {
    const now = performance.now();
    if (this.rectCache && now - this.rectCacheAt < 750) return this.rectCache;
    const sourceBoard = document.getElementById(`${source}-board`);
    const targetBoard = document.getElementById(`${target}-board`);
    const sourceRect = rectOf(sourceBoard);
    const targetRect = rectOf(targetBoard);
    this.rectCache = { sourceRect, targetRect };
    this.rectCacheAt = now;
    return this.rectCache;
  }

  applyGraphics(graphics = {}) {
    this.graphics = { ...this.graphics, ...graphics };
  }

  play({ source = 'player', target = 'ai', attack = 1 } = {}) {
    if (getEffectsQuality(this.graphics).level === 'off') return;
    const now = performance.now();
    // Keep the old burst throttle, but the actual visual is now canvas based.
    if (now - this.lastPlayAt < 90) return;
    this.lastPlayAt = now;

    const { sourceRect, targetRect } = this.getBoardRects(source, target);
    if (!sourceRect || !targetRect) return;
    effectsCanvas.playAttackEnergy({ sourceRect, targetRect, source, target, attack, graphics: this.graphics });
  }
}
