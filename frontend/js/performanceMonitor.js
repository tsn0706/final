export class PerformanceMonitor {
  constructor({ settings } = {}) {
    this.settings = settings;
    this.frameSamples = [];
    this.lastFrameAt = performance.now();
    this.lastPaintAt = 0;
    this.metrics = { frameMs: 0, fps: 0, bgMs: 0, particles: 0, bgBlocks: 0, trails: 0, fxUpdateFps: 0, lastAttack: null };
    this.fpsEl = this.makeEl('headtris-fps-counter');
    this.panelEl = this.makeEl('headtris-perf-panel');
  }

  makeEl(className) {
    const el = document.createElement('div');
    el.className = className;
    document.body.appendChild(el);
    return el;
  }

  frame(now = performance.now()) {
    const dt = now - this.lastFrameAt;
    this.lastFrameAt = now;
    if (dt > 0 && dt < 250) this.frameSamples.push(dt);
    if (this.frameSamples.length > 48) this.frameSamples.shift();
    if (now - this.lastPaintAt > 160) this.paint();
  }

  measure(name, fn) {
    const start = performance.now();
    const out = fn();
    const cost = performance.now() - start;
    if (name === 'background') this.metrics.bgMs = cost;
    return out;
  }

  setEntities({ bgBlocks = 0, particles = 0, trails = 0, fxUpdateFps = 0 } = {}) {
    this.metrics.bgBlocks = bgBlocks;
    this.metrics.particles = particles;
    this.metrics.trails = trails;
    this.metrics.fxUpdateFps = fxUpdateFps;
  }

  recordAttack(detail) {
    this.metrics.lastAttack = detail;
    if (this.settings?.graphics?.attackProfiling) {
      const lines = detail?.lines ?? '?';
      console.groupCollapsed(`[Attack Perf] ${lines} lines | total=${fmt(detail.total)}ms`);
      console.log(`logic: ${fmt(detail.logic)}ms`);
      console.log(`board fx: ${fmt(detail.boardFx)}ms`);
      console.log(`background: ${fmt(detail.background)}ms`);
      console.log(`attack energy: ${fmt(detail.energy)}ms`);
      console.log(`garbage/ui: ${fmt(detail.garbage)}ms`);
      console.groupEnd();
    }
    this.paint(true);
  }

  paint(force = false) {
    const now = performance.now();
    if (!force && now - this.lastPaintAt < 160) return;
    this.lastPaintAt = now;
    const avg = this.frameSamples.reduce((a, b) => a + b, 0) / Math.max(1, this.frameSamples.length);
    this.metrics.frameMs = avg;
    this.metrics.fps = avg > 0 ? 1000 / avg : 0;
    const g = this.settings?.graphics || {};
    this.fpsEl.classList.toggle('is-visible', !!g.showFPS);
    this.panelEl.classList.toggle('is-visible', !!g.showPerformanceOverlay);
    this.fpsEl.textContent = `FPS ${Math.round(this.metrics.fps)}`;
    const attack = this.metrics.lastAttack;
    const attackText = attack
      ? `\nATTACK ${attack.lines}L: ${fmt(attack.total)}ms\n  board ${fmt(attack.boardFx)} | bg ${fmt(attack.background)} | energy ${fmt(attack.energy)} | ui ${fmt(attack.garbage)}`
      : '\nATTACK: --';
    const entityText = g.showEntityCounter
      ? `\n\nOBJECTS\nBG Blocks: ${this.metrics.bgBlocks}\nParticles: ${this.metrics.particles}\nTrails: ${this.metrics.trails}\nFX FPS: ${this.metrics.fxUpdateFps}`
      : '';
    this.panelEl.textContent = `PERFORMANCE\nFPS: ${Math.round(this.metrics.fps)}\nFrame: ${fmt(this.metrics.frameMs)}ms\nBG: ${fmt(this.metrics.bgMs)}ms${attackText}${entityText}`;
  }


  getDebugSnapshot() {
    const attack = this.metrics.lastAttack;
    const attackText = attack
      ? `ATTACK ${attack.lines}L: ${fmt(attack.total)}ms\n  BOARD: ${fmt(attack.boardFx)}ms\n  BG: ${fmt(attack.background)}ms\n  ENERGY: ${fmt(attack.energy)}ms\n  UI: ${fmt(attack.garbage)}ms`
      : 'ATTACK: --';

    return [
      'PERFORMANCE',
      `FPS: ${Math.round(this.metrics.fps)}`,
      `FRAME: ${fmt(this.metrics.frameMs)}ms`,
      `BG: ${fmt(this.metrics.bgMs)}ms`,
      '',
      attackText,
      '',
      'OBJECTS',
      `BG BLOCKS: ${this.metrics.bgBlocks}`,
      `PARTICLES: ${this.metrics.particles}`,
      `TRAILS: ${this.metrics.trails}`,
      `FX FPS: ${this.metrics.fxUpdateFps}`,
    ].join('\n');
  }
}

function fmt(n) {
  return Number.isFinite(Number(n)) ? Number(n).toFixed(1) : '0.0';
}
