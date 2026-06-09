import {
  getEffectsQuality,
  scaleParticleCount,
  scaleEffectDuration,
  getEffectsUpdateFps,
  scaleAllClearGridCount,
} from './effectsQuality.js';

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function easeOutCubic(t) {
  return 1 - Math.pow(1 - t, 3);
}

function easeOutQuart(t) {
  return 1 - Math.pow(1 - t, 4);
}

function randomBetween(min, max) {
  return min + Math.random() * (max - min);
}

class FxPool {
  constructor(factory, max = 512) {
    this.factory = factory;
    this.max = max;
    this.free = [];
    this.created = 0;
  }

  acquire() {
    const item = this.free.pop() || this.factory();
    item.active = true;
    this.created += this.created < this.max ? 1 : 0;
    return item;
  }

  release(item) {
    if (!item) return;
    item.active = false;
    if (this.free.length < this.max) this.free.push(item);
  }

  clear() {
    this.free.length = 0;
    this.created = 0;
  }
}

function newBolt() {
  return { active: false, from: { x: 0, y: 0 }, to: { x: 0, y: 0 }, power: 1, start: 0, end: 0, index: 0 };
}

function newFlare() {
  return { active: false, x: 0, y: 0, power: 1, start: 0, end: 0 };
}

function newCell() {
  return { active: false, x: 0, y: 0, w: 0, h: 0, scatterX: 0, scatterY: 0, start: 0, end: 0 };
}

function newParticle() {
  return { active: false, x: 0, y: 0, tx: 0, ty: 0, size: 1, start: 0, end: 0, kind: 'allClear' };
}

class EffectsCanvasLayer {
  constructor() {
    this.canvas = null;
    this.ctx = null;
    this.dpr = 1;
    this.width = 0;
    this.height = 0;
    this.rafId = 0;
    this.lastTime = 0;
    this.lastDrawTime = 0;
    this.running = false;
    this.graphics = { effectsQuality: 'high' };
    this.bolts = [];
    this.flares = [];
    this.allClearCells = [];
    this.allClearParticles = [];
    this.tspinParticles = [];
    this.boltPool = new FxPool(newBolt, 96);
    this.flarePool = new FxPool(newFlare, 48);
    this.cellPool = new FxPool(newCell, 240);
    this.particlePool = new FxPool(newParticle, 256);
    this.resizeHandler = () => this.resize();
  }

  applyGraphics(graphics = {}) {
    this.graphics = { ...this.graphics, ...graphics };
  }

  ensureCanvas() {
    if (this.canvas) return;
    const canvas = document.createElement('canvas');
    canvas.id = 'effects-canvas';
    canvas.className = 'effects-canvas-layer';
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.position = 'fixed';
    canvas.style.inset = '0';
    canvas.style.width = '100vw';
    canvas.style.height = '100vh';
    canvas.style.pointerEvents = 'none';
    canvas.style.zIndex = '29';
    canvas.style.contain = 'strict';
    document.body.appendChild(canvas);
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: true, desynchronized: true });
    window.addEventListener('resize', this.resizeHandler, { passive: true });
    this.resize();
  }

  resize() {
    if (!this.canvas) return;
    this.dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
    this.width = window.innerWidth || document.documentElement.clientWidth || 1;
    this.height = window.innerHeight || document.documentElement.clientHeight || 1;
    const pxW = Math.max(1, Math.floor(this.width * this.dpr));
    const pxH = Math.max(1, Math.floor(this.height * this.dpr));
    if (this.canvas.width !== pxW) this.canvas.width = pxW;
    if (this.canvas.height !== pxH) this.canvas.height = pxH;
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
  }

  start(graphics = this.graphics) {
    this.applyGraphics(graphics);
    if (getEffectsQuality(this.graphics).level === 'off') return;
    this.ensureCanvas();
    if (this.running) return;
    this.running = true;
    const now = performance.now();
    this.lastTime = now;
    this.lastDrawTime = 0;
    this.rafId = requestAnimationFrame((time) => this.tick(time));
  }

  stopIfIdle() {
    if (this.bolts.length || this.flares.length || this.allClearCells.length || this.allClearParticles.length || this.tspinParticles.length) return;
    this.running = false;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = 0;
    if (this.ctx && this.canvas) this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  tick(time) {
    if (!this.running || !this.ctx) return;
    this.rafId = requestAnimationFrame((next) => this.tick(next));

    const fps = getEffectsUpdateFps(this.graphics);
    if (fps <= 0) {
      this.clearAll();
      this.stopIfIdle();
      return;
    }
    const minInterval = 1000 / fps;
    if (this.lastDrawTime && time - this.lastDrawTime < minInterval) return;
    this.lastDrawTime = time;
    this.lastTime = time;

    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    this.drawAllClearCells(ctx, time);
    this.drawAllClearParticles(ctx, time);
    this.drawAttackBolts(ctx, time);
    this.drawFlares(ctx, time);
    this.drawTSpinParticles(ctx, time);

    this.sweepExpired(time);
    this.stopIfIdle();
  }

  sweepList(list, pool, time) {
    let write = 0;
    for (let read = 0; read < list.length; read += 1) {
      const item = list[read];
      if (time < item.end) {
        list[write] = item;
        write += 1;
      } else {
        pool.release(item);
      }
    }
    list.length = write;
  }

  sweepExpired(time) {
    this.sweepList(this.bolts, this.boltPool, time);
    this.sweepList(this.flares, this.flarePool, time);
    this.sweepList(this.allClearCells, this.cellPool, time);
    this.sweepList(this.allClearParticles, this.particlePool, time);
    this.sweepList(this.tspinParticles, this.particlePool, time);
  }

  clearAll() {
    this.releaseList(this.bolts, this.boltPool);
    this.releaseList(this.flares, this.flarePool);
    this.releaseList(this.allClearCells, this.cellPool);
    this.releaseList(this.allClearParticles, this.particlePool);
    this.releaseList(this.tspinParticles, this.particlePool);
  }

  releaseList(list, pool) {
    for (const item of list) pool.release(item);
    list.length = 0;
  }

  playAttackEnergy({ sourceRect, targetRect, source = 'player', target = 'ai', attack = 1, graphics = {} } = {}) {
    this.applyGraphics(graphics);
    const quality = getEffectsQuality(this.graphics);
    if (!sourceRect || !targetRect || quality.level === 'off') return;
    this.ensureCanvas();
    const now = performance.now();
    const power = clamp(Number(attack) || 1, 1, 10);
    const to = this.targetImpactPointFromRect(targetRect, target);
    if (!to) return;
    const count = Math.max(1, Math.min(scaleParticleCount(4, this.graphics, { min: 0, max: 4 }), Math.ceil(power / 4)));
    const boltDuration = scaleEffectDuration(380, this.graphics);
    const flareDuration = scaleEffectDuration(420, this.graphics);
    for (let i = 0; i < count; i += 1) {
      const from = this.randomBoardOriginFromRect(sourceRect, source);
      if (!from) continue;
      const bolt = this.boltPool.acquire();
      bolt.from.x = from.x;
      bolt.from.y = from.y;
      bolt.to.x = to.x;
      bolt.to.y = to.y;
      bolt.power = power;
      bolt.start = now + i * 28;
      bolt.end = now + boltDuration + i * 28;
      bolt.index = i;
      this.bolts.push(bolt);
    }
    const flare = this.flarePool.acquire();
    flare.x = to.x;
    flare.y = to.y;
    flare.power = power;
    flare.start = now + 40;
    flare.end = now + 40 + flareDuration;
    this.flares.push(flare);
    this.start(this.graphics);
  }

  playAllClear({ rect, graphics = {}, config = {} } = {}) {
    this.applyGraphics(graphics);
    const quality = getEffectsQuality(this.graphics);
    if (!rect || rect.width <= 0 || rect.height <= 0 || quality.level === 'off') return;
    this.ensureCanvas();
    const now = performance.now();
    const cols = 10;
    const rows = 20;
    const cellW = rect.width / cols;
    const cellH = rect.height / rows;
    const requestedCells = Number(config.gridCells ?? 96);
    const gridCells = Math.min(cols * rows, scaleAllClearGridCount(requestedCells, this.graphics, { min: 0, max: cols * rows }));
    const step = Math.max(1, Math.ceil((cols * rows) / Math.max(1, gridCells)));
    const center = (cols - 1) / 2;
    let index = 0;
    let made = 0;
    const cellDuration = scaleEffectDuration(760, this.graphics);
    for (let y = rows - 1; y >= 0; y -= 1) {
      for (let x = 0; x < cols; x += 1) {
        if (gridCells <= 0) break;
        if (index % step !== 0) {
          index += 1;
          continue;
        }
        const distance = Math.abs(x - center);
        const verticalOffset = Math.abs((rows - 1 - y) - rows * 0.5) / rows;
        const delay = 160 + distance * 44 + verticalOffset * 46 + Math.random() * 24;
        const scatterSide = x < center ? -1 : 1;
        const cell = this.cellPool.acquire();
        cell.x = rect.left + x * cellW;
        cell.y = rect.top + y * cellH;
        cell.w = cellW;
        cell.h = cellH;
        cell.scatterX = scatterSide * (12 + distance * 5 + Math.random() * 8);
        cell.scatterY = -8 + Math.random() * 16;
        cell.start = now + delay;
        cell.end = now + delay + cellDuration;
        this.allClearCells.push(cell);
        made += 1;
        index += 1;
        if (made >= gridCells) break;
      }
    }

    const baseParticles = Number(config.particles ?? 22);
    const particleCount = scaleParticleCount(baseParticles, this.graphics, { min: 0 });
    const particleDuration = scaleEffectDuration(780, this.graphics);
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    for (let i = 0; i < particleCount; i += 1) {
      const side = i % 2 === 0 ? -1 : 1;
      const y = -68 + Math.random() * 136;
      const x = side * (8 + Math.random() * 34);
      const p = this.particlePool.acquire();
      p.kind = 'allClear';
      p.x = cx + x;
      p.y = cy + y;
      p.tx = side * (42 + Math.random() * 128);
      p.ty = y + (-30 + Math.random() * 60);
      p.size = 4 + Math.random() * 3;
      p.start = now + 180 + Math.random() * 360;
      p.end = p.start + particleDuration;
      this.allClearParticles.push(p);
    }
    this.start(this.graphics);
  }

  playTSpinReady({ x, y, graphics = {} } = {}) {
    this.applyGraphics(graphics);
    if (getEffectsQuality(this.graphics).level === 'off') return;
    this.ensureCanvas();
    const now = performance.now();
    const particles = scaleParticleCount(26, this.graphics, { min: 0 });
    const duration = scaleEffectDuration(760, this.graphics);
    for (let i = 0; i < particles; i += 1) {
      const angle = (Math.PI * 2 * i) / Math.max(1, particles) + Math.random() * 0.35;
      const distance = 26 + Math.random() * 46;
      const p = this.particlePool.acquire();
      p.kind = 'tspin';
      p.x = x;
      p.y = y;
      p.tx = Math.cos(angle) * distance;
      p.ty = Math.sin(angle) * distance;
      p.size = 5 + Math.random() * 5;
      p.start = now + Math.random() * 52;
      p.end = now + duration;
      this.tspinParticles.push(p);
    }
    this.start(this.graphics);
  }

  clearAllClear() {
    this.releaseList(this.allClearCells, this.cellPool);
    this.releaseList(this.allClearParticles, this.particlePool);
  }

  drawAttackBolts(ctx, time) {
    const glow = getEffectsQuality(this.graphics).glowMultiplier;
    for (const bolt of this.bolts) {
      if (time < bolt.start) continue;
      const t = clamp((time - bolt.start) / (bolt.end - bolt.start), 0, 1);
      const dx = bolt.to.x - bolt.from.x;
      const dy = bolt.to.y - bolt.from.y;
      const progress = easeOutQuart(t);
      const sx = bolt.from.x;
      const sy = bolt.from.y;
      const ex = bolt.from.x + dx * progress;
      const ey = bolt.from.y + dy * progress;
      const alpha = Math.sin(Math.PI * t) * Math.max(0.58, 0.95 - bolt.index * 0.10);
      const width = Math.max(2, Math.min(7, 2 + bolt.power * 0.55));
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      ctx.lineCap = 'round';
      ctx.lineWidth = width + 8 * glow;
      ctx.strokeStyle = `rgba(98, 220, 255, ${alpha * 0.16 * glow})`;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.lineWidth = width;
      const grad = ctx.createLinearGradient(sx, sy, ex, ey);
      grad.addColorStop(0, `rgba(93,218,255,0)`);
      grad.addColorStop(0.35, `rgba(93,218,255,${alpha * 0.55})`);
      grad.addColorStop(0.58, `rgba(255,255,255,${alpha})`);
      grad.addColorStop(0.82, `rgba(147,94,255,${alpha * 0.65})`);
      grad.addColorStop(1, `rgba(147,94,255,0)`);
      ctx.strokeStyle = grad;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.restore();
    }
  }

  drawFlares(ctx, time) {
    const glow = getEffectsQuality(this.graphics).glowMultiplier;
    for (const flare of this.flares) {
      if (time < flare.start) continue;
      const t = clamp((time - flare.start) / (flare.end - flare.start), 0, 1);
      const alpha = Math.sin(Math.PI * t) * 0.95;
      const radius = (10 + Math.min(8, flare.power)) * (0.4 + easeOutCubic(t) * 1.9);
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      ctx.translate(flare.x, flare.y);
      ctx.rotate(Math.PI / 4 + t * Math.PI / 2);
      ctx.strokeStyle = `rgba(166,232,255,${alpha})`;
      ctx.lineWidth = 1.5;
      if (glow > 0) {
        ctx.shadowColor = 'rgba(112,225,255,.75)';
        ctx.shadowBlur = 18 * glow;
      }
      ctx.strokeRect(-radius / 2, -radius / 2, radius, radius);
      ctx.restore();
    }
  }

  drawAllClearCells(ctx, time) {
    const glow = getEffectsQuality(this.graphics).glowMultiplier;
    for (const cell of this.allClearCells) {
      if (time < cell.start) continue;
      const t = clamp((time - cell.start) / (cell.end - cell.start), 0, 1);
      let alpha;
      let scale;
      if (t < 0.18) {
        alpha = t / 0.18 * 0.96;
        scale = 0.68 + (t / 0.18) * 0.34;
      } else if (t < 0.42) {
        const k = (t - 0.18) / 0.24;
        alpha = 0.96 - k * 0.22;
        scale = 1.02 - k * 0.2;
      } else {
        const k = (t - 0.42) / 0.58;
        alpha = 0.74 * (1 - k);
        scale = 0.82 * (1 - k) + 0.04 * k;
      }
      const moveT = easeOutCubic(Math.max(0, (t - 0.42) / 0.58));
      const x = cell.x + cell.scatterX * moveT + cell.w * (1 - scale) / 2;
      const y = cell.y + cell.scatterY * moveT + cell.h * (1 - scale) / 2;
      const w = cell.w * scale - 2;
      const h = cell.h * scale - 2;
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      const grad = ctx.createLinearGradient(x, y, x + w, y + h);
      grad.addColorStop(0, `rgba(255,255,255,${alpha * 0.72})`);
      grad.addColorStop(0.45, `rgba(95,224,255,${alpha * 0.48})`);
      grad.addColorStop(1, `rgba(190,98,255,${alpha * 0.28})`);
      ctx.fillStyle = grad;
      if (glow > 0) {
        ctx.shadowColor = 'rgba(95,224,255,.4)';
        ctx.shadowBlur = 8 * glow;
      }
      ctx.fillRect(x + 1, y + 1, Math.max(1, w), Math.max(1, h));
      ctx.restore();
    }
  }

  drawAllClearParticles(ctx, time) {
    const glow = getEffectsQuality(this.graphics).glowMultiplier;
    for (const p of this.allClearParticles) {
      if (time < p.start) continue;
      const t = clamp((time - p.start) / (p.end - p.start), 0, 1);
      const k = easeOutCubic(t);
      const alpha = Math.sin(Math.PI * t);
      const x = p.x + p.tx * k;
      const y = p.y + p.ty * k;
      const size = p.size * (0.35 + k * 0.75);
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      ctx.translate(x, y);
      ctx.rotate(Math.PI / 4 + k * Math.PI);
      ctx.fillStyle = `rgba(165,236,255,${alpha * 0.95})`;
      if (glow > 0) {
        ctx.shadowColor = 'rgba(190,98,255,.65)';
        ctx.shadowBlur = 12 * glow;
      }
      ctx.fillRect(-size / 2, -size / 2, size, size);
      ctx.restore();
    }
  }

  drawTSpinParticles(ctx, time) {
    const glow = getEffectsQuality(this.graphics).glowMultiplier;
    for (const p of this.tspinParticles) {
      if (time < p.start) continue;
      const t = clamp((time - p.start) / (p.end - p.start), 0, 1);
      const k = easeOutCubic(t);
      const alpha = Math.sin(Math.PI * t);
      const x = p.x + p.tx * k;
      const y = p.y + p.ty * k;
      const size = p.size * (1 - t * 0.5);
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      ctx.fillStyle = `rgba(204,105,255,${alpha * 0.9})`;
      if (glow > 0) {
        ctx.shadowColor = 'rgba(190,98,255,.75)';
        ctx.shadowBlur = 10 * glow;
      }
      ctx.beginPath();
      ctx.arc(x, y, size / 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  randomBoardOriginFromRect(r, side) {
    if (!r) return null;
    const verticalBandTop = r.top + r.height * 0.16;
    const verticalBandBottom = r.top + r.height * 0.78;
    const xJitter = Math.min(42, r.width * 0.18);
    const isPlayer = side === 'player';
    return {
      x: isPlayer
        ? randomBetween(r.right - xJitter, r.right + xJitter * 1.3)
        : randomBetween(r.left - xJitter * 1.3, r.left + xJitter),
      y: randomBetween(verticalBandTop, verticalBandBottom),
    };
  }

  targetImpactPointFromRect(r, side) {
    if (!r) return null;
    const isPlayer = side === 'player';
    return {
      x: isPlayer ? r.right + Math.min(26, r.width * 0.10) : r.left - Math.min(26, r.width * 0.10),
      y: r.top + r.height * 0.54,
    };
  }

  getDebugStats() {
    return {
      fxBolts: this.bolts.length,
      fxFlares: this.flares.length,
      fxAllClearCells: this.allClearCells.length,
      fxAllClearParticles: this.allClearParticles.length,
      fxTSpinParticles: this.tspinParticles.length,
      fxPoolFree: this.boltPool.free.length + this.flarePool.free.length + this.cellPool.free.length + this.particlePool.free.length,
      fxUpdateFps: getEffectsUpdateFps(this.graphics),
    };
  }
}

export const effectsCanvas = new EffectsCanvasLayer();
window.headtrisEffectsCanvas = effectsCanvas;
