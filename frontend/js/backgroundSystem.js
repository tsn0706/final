import {
  BACKGROUND_SHAPES as SHAPES,
  BACKGROUND_COLORS as COLORS,
  BACKGROUND_COLOR_RGB as COLOR_RGB,
  BACKGROUND_PIECES as PIECES,
  BACKGROUND_LAYERS as LAYERS,
} from './backgroundConfig.js';
import { getEffectsQuality } from './effectsQuality.js';

const rand = (min, max) => min + Math.random() * (max - min);
const choice = (arr) => arr[Math.floor(Math.random() * arr.length)];
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

const QUALITY_FRAME_MS = {
  ultra: 1000 / 45,
  high: 1000 / 40,
  medium: 1000 / 30,
  low: 1000 / 24,
  off: 1000 / 18,
};

/**
 * Phase 3: Canvas background renderer.
 *
 * Public API is intentionally kept compatible with the old DOM BackgroundSystem:
 * - applyGraphics(g)
 * - update(now)
 * - reactToAttack(lines)
 * - reactToCombo(combo)
 * - reactToB2B(count)
 * - reactToPerfectClear()
 * - attractToPoint(x, y, strength, radius)
 *
 * The old version created one DOM subtree per background block and updated CSS
 * variables every background frame. This version draws every block and trail into
 * one canvas, keeps only plain JS objects, and shakes the whole layer instead of
 * touching every visible block during attacks.
 */
export class BackgroundSystem {
  constructor({ rootId = 'background-layer' } = {}) {
    this.root = document.getElementById(rootId);
    this.canvas = null;
    this.ctx = null;
    this.dpr = 1;
    this.width = innerWidth;
    this.height = innerHeight;
    this.pieces = [];
    this.mouse = { x: innerWidth / 2, y: innerHeight / 2, active: false };
    this.lastTime = performance.now();
    this.spawnLaneCursor = 0;
    this.recycleCursor = 0;
    this.buttonAttractor = null;
    this.motionEnabled = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.visibleMax = 0;
    this.drawnCount = 0;
    this.trailCount = 0;
    this.collisionFrame = 0;
    this.collisionForces = [];
    // Canvas drawing can become slower than the old DOM version if we recreate
    // gradients / shadows for every cell on every frame. Cache small offscreen
    // sprites by type + size bucket + visual variant, then drawImage each frame.
    this.spriteCache = new Map();
    this.trailSpriteCache = new Map();
    this.maxSpriteCacheSize = 360;
    this.globalImpactY = 0;
    this.globalImpactV = 0;
    this.globalShake = 0;
    this.globalGlow = 0;
    this.speedBoost = 0;
    this.graphics = {
      effectsQuality: 'high',
      backgroundBlocks: true,
      backgroundDensity: 75,
      backgroundCollision: false,
      backgroundMouseInteraction: true,
      trails: true,
      glowEffects: true,
      screenShake: true,
    };

    if (!this.root) return;
    this.root.replaceChildren();
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'background-canvas';
    this.canvas.setAttribute('aria-hidden', 'true');
    this.root.appendChild(this.canvas);
    this.ctx = this.canvas.getContext('2d', { alpha: true });

    this.onMouseMove = (event) => {
      this.mouse.x = event.clientX;
      this.mouse.y = event.clientY;
      this.mouse.active = true;
    };
    this.onMouseLeave = () => { this.mouse.active = false; };
    this.onResize = () => this.resize(true);

    window.addEventListener('mousemove', this.onMouseMove, { passive: true });
    window.addEventListener('mouseleave', this.onMouseLeave, { passive: true });
    window.addEventListener('resize', this.onResize);

    this.resize(false);
    this.prewarm();
  }

  resize(keepPieces = true) {
    if (!this.canvas || !this.ctx) return;
    this.width = innerWidth;
    this.height = innerHeight;
    this.dpr = Math.min(1.5, window.devicePixelRatio || 1);
    this.canvas.width = Math.ceil(this.width * this.dpr);
    this.canvas.height = Math.ceil(this.height * this.dpr);
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.spriteCache.clear();
    this.trailSpriteCache.clear();
    if (!keepPieces) return;
    for (const piece of this.pieces) {
      piece.x = clamp(piece.x, -piece.size * 0.6, this.width + piece.size * 0.2);
    }
  }

  prewarm() {
    this.pieces = [];
    const layers = LAYERS.length ? LAYERS : [{ name: 'near', count: 28, size: [68, 170], speed: [16, 50], opacity: [0.2, 0.36], drift: [8, 24], mouse: 0.78, trail: [0.82, 1.32] }];
    for (const layer of layers) {
      const startY = -this.height * 0.08;
      const endY = this.height * 1.22;
      const band = (endY - startY) / layer.count;
      for (let i = 0; i < layer.count; i += 1) {
        const y = startY + band * i + rand(-band * 0.24, band * 0.24);
        this.addPiece(layer, y, i);
      }
    }
    this.applyDensity();
  }

  addPiece(layer, y = this.height + rand(20, 260), laneIndex = null) {
    const type = choice(PIECES);
    const size = rand(layer.size[0], layer.size[1]);
    const x = this.pickSpawnX(size, laneIndex);
    this.pieces.push({
      type,
      layer: layer.name,
      layerMouse: layer.mouse ?? 0.6,
      x,
      y,
      size,
      speed: rand(layer.speed[0], layer.speed[1]),
      baseOpacity: rand(layer.opacity[0], layer.opacity[1]),
      spawnAlpha: 1,
      spawnFadeDuration: 0.9,
      trailBase: rand(layer.trail[0], layer.trail[1]),
      drift: rand(layer.drift[0], layer.drift[1]),
      driftPhase: rand(0, Math.PI * 2),
      driftSpeed: rand(0.045, 0.13),
      rot: rand(-16, 16),
      rotSpeed: rand(-2.5, 2.5),
      mouseX: 0,
      mouseY: 0,
      collisionX: 0,
      collisionY: 0,
      collisionVX: 0,
      collisionVY: 0,
      shake: 0,
      impactY: 0,
      impactV: 0,
      shakeX: 0,
      shakeY: 0,
      shakeR: 0,
      glow: 0,
      comboGlow: 0,
      hoverGlow: 0,
      trailBoost: 0,
      prevRenderX: x,
      prevRenderY: y,
      trailVX: 0,
      trailVY: size * 0.22,
      visible: true,
    });
  }

  applyGraphics(graphics = {}) {
    this.graphics = { ...this.graphics, ...graphics };
    if (!this.root) return;
    this.root.style.display = this.graphics.backgroundBlocks ? '' : 'none';
    this.applyDensity();
    this.clearIfDisabled();
  }

  applyDensity() {
    const pct = Math.max(25, Math.min(100, Number(this.graphics.backgroundDensity) || 75));
    this.visibleMax = Math.ceil(this.pieces.length * pct / 100);
    for (let i = 0; i < this.pieces.length; i += 1) {
      this.pieces[i].visible = i < this.visibleMax;
    }
  }

  clearIfDisabled() {
    if (!this.ctx || this.graphics.backgroundBlocks) return;
    this.ctx.clearRect(0, 0, this.width, this.height);
  }

  getTargetFrameMs() {
    return QUALITY_FRAME_MS[this.graphics.effectsQuality] ?? QUALITY_FRAME_MS.high;
  }

  update(now = performance.now()) {
    if (!this.root || !this.ctx || !this.graphics.backgroundBlocks) return;
    const elapsedMs = now - this.lastTime;
    if (elapsedMs < this.getTargetFrameMs()) return;
    const dt = Math.min(100, elapsedMs) / 1000;
    this.lastTime = now;

    if (this.buttonAttractor) {
      this.buttonAttractor.ttl -= dt;
      if (this.buttonAttractor.ttl <= 0) this.buttonAttractor = null;
    }
    this.speedBoost = Math.max(0, this.speedBoost - dt * 0.28);
    this.stepGlobalShake(dt);
    this.applySoftCollisions(dt);
    this.stepPieces(dt);
    this.draw();
  }

  stepGlobalShake(dt) {
    const spring = 48;
    const damping = 10.5;
    if (Math.abs(this.globalImpactY) > 0.04 || Math.abs(this.globalImpactV) > 0.04) {
      this.globalImpactV += -this.globalImpactY * spring * dt;
      this.globalImpactV *= Math.max(0, 1 - damping * dt);
      this.globalImpactY += this.globalImpactV * dt;
    } else {
      this.globalImpactY = 0;
      this.globalImpactV = 0;
    }
    this.globalShake = Math.max(0, this.globalShake - dt * 12.5);
    this.globalGlow = Math.max(0, this.globalGlow - dt * 28);
    if (this.graphics.screenShake) {
      const x = rand(-this.globalShake, this.globalShake) * 0.35;
      const y = this.globalImpactY + rand(-this.globalShake, this.globalShake) * 0.18;
      const r = rand(-this.globalShake * 0.018, this.globalShake * 0.018);
      this.root.style.transform = `translate3d(${x.toFixed(2)}px, ${y.toFixed(2)}px, 0) rotate(${r.toFixed(3)}deg)`;
    } else {
      this.root.style.transform = '';
    }
  }

  stepPieces(dt) {
    const fxQuality = getEffectsQuality(this.graphics);
    for (let i = 0; i < this.pieces.length; i += 1) {
      const piece = this.pieces[i];
      if (this.motionEnabled) {
        const spawnSpeedEase = 0.58 + 0.42 * piece.spawnAlpha;
        piece.y -= piece.speed * (1 + this.speedBoost) * spawnSpeedEase * dt;
        piece.rot += piece.rotSpeed * dt;
        piece.driftPhase += piece.driftSpeed * dt;
      }
      if (piece.y < -piece.size - 110) this.recyclePiece(piece);
      if (!piece.visible) continue;

      const isInteractiveLOD = this.isInteractivePiece(piece, i);
      const mouse = (isInteractiveLOD && this.graphics.backgroundMouseInteraction && this.graphics.glowEffects)
        ? this.getMouseOffset(piece, dt)
        : this.releaseMouseOffset(piece, dt);
      if (isInteractiveLOD) this.applyButtonAttractor(piece, dt);

      const driftX = Math.sin(piece.driftPhase) * piece.drift;
      const localShake = this.graphics.screenShake ? this.getLargePieceShakeOffset(piece, dt) : this.releaseLargePieceShake(piece, dt);
      const renderX = piece.x + driftX + piece.mouseX + piece.collisionX + localShake.x;
      const renderY = piece.y + piece.mouseY + piece.collisionY + localShake.y;
      const trail = this.graphics.trails
        ? (piece.trailBase + this.speedBoost * 0.82 + piece.trailBoost * 0.42 + (piece.speed / 48) * 0.35) * fxQuality.trailMultiplier
        : 0;
      this.updateTrailVector(piece, renderX, renderY, trail, dt);

      piece.renderX = renderX;
      piece.renderY = renderY;
      piece.renderRot = piece.rot + localShake.r;
      piece.renderGlow = this.graphics.glowEffects
        ? Math.max(piece.glow, piece.comboGlow, piece.hoverGlow, mouse.contact ? 38 : 0, this.globalGlow * 0.55) * fxQuality.glowMultiplier
        : 0;
      piece.renderHovered = this.graphics.backgroundMouseInteraction && this.graphics.glowEffects && piece.hoverGlow > 1;
      piece.renderAttacked = piece.shake > 0.8 || piece.glow > 12 || this.globalGlow > 4;
      piece.renderTrail = trail;
      piece.spawnAlpha = Math.min(1, piece.spawnAlpha + dt / piece.spawnFadeDuration);
      piece.glow = Math.max(0, piece.glow - dt * 32);
      piece.comboGlow = Math.max(0, piece.comboGlow - dt * 20);
      piece.hoverGlow = Math.max(0, piece.hoverGlow - dt * 24);
      piece.trailBoost = Math.max(0, piece.trailBoost - dt * 1.45);
    }
  }

  isInteractivePiece(piece, index) {
    // LOD: only near pieces always run mouse/attractor work. Mid/far layers are
    // sampled if more layers are added later. Current config has near only, so
    // density still controls how many active pieces participate.
    if (!piece.visible) return false;
    if (piece.layer === 'near') return true;
    if (piece.layer === 'mid') return index % 2 === 0;
    return index % 4 === 0;
  }

  isOnScreen(piece, margin = 220) {
    const x = piece.renderX ?? piece.x;
    const y = piece.renderY ?? piece.y;
    return x > -piece.size - margin && x < this.width + margin && y > -piece.size - margin && y < this.height + margin;
  }

  draw() {
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);
    ctx.globalCompositeOperation = 'source-over';
    this.drawnCount = 0;
    this.trailCount = 0;

    for (let i = this.pieces.length - 1; i >= 0; i -= 1) {
      const piece = this.pieces[i];
      if (!piece.visible || !this.isOnScreen(piece)) continue;
      if (this.graphics.trails && piece.renderTrail > 0.02) {
        this.drawTrail(ctx, piece);
        this.trailCount += 1;
      }
      this.drawPiece(ctx, piece);
      this.drawnCount += 1;
    }
  }

  drawPiece(ctx, piece) {
    const glow = piece.renderGlow || 0;
    const isHovered = !!piece.renderHovered;
    const isAttacked = !!piece.renderAttacked;
    const baseOpacity = piece.baseOpacity * this.smoothstep(piece.spawnAlpha);
    const opacity = clamp(baseOpacity + (isHovered ? 0.18 : 0) + (isAttacked ? 0.12 : 0), 0, 1);
    const variant = (this.graphics.glowEffects && isHovered)
      ? 'hover'
      : (this.graphics.glowEffects && isAttacked)
        ? 'attack'
        : (this.graphics.glowEffects && glow > 7)
          ? 'glow'
          : 'normal';
    const sprite = this.getPieceSprite(piece, variant, glow);
    if (!sprite) return;

    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.translate(piece.renderX + piece.size / 2, piece.renderY + piece.size / 2);
    ctx.rotate(((piece.renderRot ?? piece.rot) * Math.PI) / 180);
    ctx.drawImage(sprite.canvas, -sprite.origin, -sprite.origin, sprite.drawSize, sprite.drawSize);
    ctx.restore();
  }

  getPieceSprite(piece, variant = 'normal', glow = 0) {
    const cells = SHAPES[piece.type] || SHAPES.T;
    const rgb = COLOR_RGB[piece.type] || '255,255,255';
    const sizeBucket = Math.max(24, Math.round(piece.size / 4) * 4);
    const glowBucket = this.graphics.glowEffects ? Math.min(3, Math.floor(glow / 18)) : 0;
    const key = `${piece.type}|${sizeBucket}|${variant}|${glowBucket}|${this.graphics.glowEffects ? 1 : 0}`;
    const cached = this.spriteCache.get(key);
    if (cached) return cached;

    if (this.spriteCache.size > this.maxSpriteCacheSize) this.spriteCache.clear();

    const cell = sizeBucket / 4;
    const hasGlow = this.graphics.glowEffects && variant !== 'normal';
    const aura = hasGlow ? Math.ceil(sizeBucket * (variant === 'hover' ? 0.48 : 0.34)) : Math.ceil(sizeBucket * 0.12);
    const drawSize = sizeBucket + aura * 2;
    const canvas = document.createElement('canvas');
    const dpr = Math.min(1.5, window.devicePixelRatio || 1);
    canvas.width = Math.ceil(drawSize * dpr);
    canvas.height = Math.ceil(drawSize * dpr);
    canvas.style.width = `${drawSize}px`;
    canvas.style.height = `${drawSize}px`;
    const off = canvas.getContext('2d', { alpha: true });
    off.setTransform(dpr, 0, 0, dpr, 0, 0);
    off.translate(aura, aura);

    // One-time baked DOM-like aura. This replaces the previous per-frame
    // multi-pass shadowBlur that made v57_6 slower than the DOM version.
    if (hasGlow) {
      off.save();
      off.globalCompositeOperation = 'lighter';
      const auraAlpha = variant === 'hover' ? 0.42 : variant === 'attack' ? 0.28 : 0.18;
      off.shadowColor = `rgba(${rgb}, ${variant === 'hover' ? 0.82 : 0.55})`;
      off.shadowBlur = variant === 'hover' ? sizeBucket * 0.28 : sizeBucket * 0.18;
      off.fillStyle = `rgba(${rgb}, ${auraAlpha})`;
      for (const [cx, cy] of cells) {
        const pad = Math.max(1, cell * 0.02);
        off.fillRect(cx * cell + pad, cy * cell + pad, cell - pad * 2, cell - pad * 2);
      }
      off.restore();
    }

    off.save();
    off.globalCompositeOperation = 'source-over';
    if (this.graphics.glowEffects) {
      off.shadowColor = `rgba(${rgb}, ${variant === 'hover' ? 0.64 : variant === 'attack' ? 0.46 : 0.32})`;
      off.shadowBlur = variant === 'normal' ? Math.max(4, cell * 0.18) : Math.max(8, cell * 0.34);
    }
    for (const [cx, cy] of cells) {
      const x = cx * cell;
      const y = cy * cell;
      const pad = Math.max(1, cell * 0.02);
      const w = cell - pad * 2;
      const h = cell - pad * 2;
      this.drawDomStyleCell(off, x + pad, y + pad, w, h, cell, rgb, {
        opacity: 1,
        fillAlpha: variant === 'hover' ? 0.76 : 0.68,
        highlightAlpha: variant === 'hover' ? 0.52 : 0.38,
        highlightEndAlpha: variant === 'hover' ? 0.10 : 0.055,
        strokeAlpha: variant === 'hover' ? 1 : 0.86,
        lineWidth: variant === 'attack' ? 2 : 1,
        radius: 0,
        // Inner glow is baked only for hover/attack. Normal pieces stay cheap.
        innerGlow: hasGlow,
      });
    }
    off.restore();

    const sprite = { canvas, origin: sizeBucket / 2 + aura, drawSize };
    this.spriteCache.set(key, sprite);
    return sprite;
  }

  // Kept for compatibility with older experimental code paths. Normal drawing now
  // uses baked sprites through getPieceSprite(), not this function per frame.
  drawPieceAura(ctx, cells, cell, rgb, opacity, glow, isHovered, isAttacked) {
    const auraAlpha = clamp(opacity * (0.18 + glow / 180 + (isHovered ? 0.24 : 0) + (isAttacked ? 0.08 : 0)), 0, isHovered ? 0.72 : 0.45);
    if (auraAlpha <= 0.01) return;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.shadowColor = `rgba(${rgb}, ${auraAlpha * 0.42})`;
    ctx.shadowBlur = (isHovered ? 28 : 16) + glow * 0.4;
    ctx.fillStyle = `rgba(${rgb}, ${auraAlpha * 0.12})`;
    for (const [cx, cy] of cells) {
      const pad = Math.max(1, cell * 0.02);
      ctx.fillRect(cx * cell + pad, cy * cell + pad, cell - pad * 2, cell - pad * 2);
    }
    ctx.restore();
  }

  drawTrail(ctx, piece) {
    const amount = clamp(piece.renderTrail, 0, 2.2);
    const baseOpacity = piece.baseOpacity * this.smoothstep(piece.spawnAlpha);
    const trailOpacity = piece.layer === 'far'
      ? 0.10 + amount * 0.055
      : piece.layer === 'mid'
        ? 0.24 + amount * 0.12
        : 0.30 + amount * 0.14;
    const ghostOpacity = [0, 0.42 + amount * 0.16, 0.28 + amount * 0.10, 0.17 + amount * 0.07, 0.09 + amount * 0.045];
    const scale = [1, 0.992, 0.972, 0.948, 0.922];
    const sprite = this.getTrailSprite(piece);
    if (!sprite) return;

    ctx.save();
    ctx.translate(piece.renderX + piece.size / 2, piece.renderY + piece.size / 2);
    ctx.rotate(((piece.renderRot ?? piece.rot) * Math.PI) / 180);

    for (let g = 4; g >= 1; g -= 1) {
      const ox = piece.trailVX * g;
      const oy = piece.trailVY * g;
      const sc = scale[g];
      const ghostAlpha = baseOpacity * trailOpacity * ghostOpacity[g];
      if (ghostAlpha <= 0.002) continue;
      ctx.save();
      ctx.globalAlpha = ghostAlpha;
      ctx.translate(ox, oy);
      ctx.scale(sc, sc);
      ctx.drawImage(sprite.canvas, -sprite.origin, -sprite.origin, sprite.drawSize, sprite.drawSize);
      ctx.restore();
    }
    ctx.restore();
  }

  getTrailSprite(piece) {
    const rgb = COLOR_RGB[piece.type] || '255,255,255';
    const sizeBucket = Math.max(24, Math.round(piece.size / 4) * 4);
    const key = `${piece.type}|${sizeBucket}|trail`;
    const cached = this.trailSpriteCache.get(key);
    if (cached) return cached;
    if (this.trailSpriteCache.size > this.maxSpriteCacheSize) this.trailSpriteCache.clear();

    const cells = SHAPES[piece.type] || SHAPES.T;
    const cell = sizeBucket / 4;
    const padCanvas = Math.ceil(sizeBucket * 0.08);
    const drawSize = sizeBucket + padCanvas * 2;
    const canvas = document.createElement('canvas');
    const dpr = Math.min(1.5, window.devicePixelRatio || 1);
    canvas.width = Math.ceil(drawSize * dpr);
    canvas.height = Math.ceil(drawSize * dpr);
    const off = canvas.getContext('2d', { alpha: true });
    off.setTransform(dpr, 0, 0, dpr, 0, 0);
    off.translate(padCanvas, padCanvas);
    off.globalCompositeOperation = 'source-over';

    for (const [cx, cy] of cells) {
      const x = cx * cell;
      const y = cy * cell;
      const pad = Math.max(1, cell * 0.02);
      this.drawDomStyleCell(off, x + pad, y + pad, cell - pad * 2, cell - pad * 2, cell, rgb, {
        opacity: 1,
        fillAlpha: 0.48,
        highlightAlpha: 0.18,
        highlightEndAlpha: 0.025,
        strokeAlpha: 0.58,
        lineWidth: 1,
        radius: 0,
      });
    }
    const sprite = { canvas, origin: sizeBucket / 2 + padCanvas, drawSize };
    this.trailSpriteCache.set(key, sprite);
    return sprite;
  }

  drawDomStyleCell(ctx, x, y, w, h, cell, rgb, opts) {
    const radius = opts.radius ?? 0;
    ctx.globalAlpha = opts.opacity;
    ctx.fillStyle = `rgba(${rgb}, ${opts.fillAlpha})`;
    if (radius > 0) {
      this.roundRect(ctx, x, y, w, h, radius);
      ctx.fill();
    } else {
      ctx.fillRect(x, y, w, h);
    }

    const grad = ctx.createLinearGradient(x, y, x + w, y + h);
    grad.addColorStop(0, `rgba(255,255,255,${opts.highlightAlpha})`);
    grad.addColorStop(1, `rgba(255,255,255,${opts.highlightEndAlpha})`);
    ctx.fillStyle = grad;
    if (radius > 0) {
      this.roundRect(ctx, x, y, w, h, radius);
      ctx.fill();
    } else {
      ctx.fillRect(x, y, w, h);
    }

    ctx.strokeStyle = `rgba(${rgb}, ${opts.strokeAlpha})`;
    ctx.lineWidth = Math.max(opts.lineWidth ?? 1, cell * 0.012);
    if (radius > 0) {
      this.roundRect(ctx, x, y, w, h, radius);
      ctx.stroke();
    } else {
      ctx.strokeRect(x, y, w, h);
    }

    if (opts.innerGlow) {
      ctx.save();
      ctx.globalAlpha = opts.opacity;
      ctx.globalCompositeOperation = 'lighter';
      ctx.strokeStyle = `rgba(${rgb}, 0.22)`;
      ctx.lineWidth = Math.max(1, cell * 0.055);
      ctx.shadowColor = `rgba(${rgb}, 0.40)`;
      ctx.shadowBlur = Math.max(5, cell * 0.18);
      if (radius > 0) {
        this.roundRect(ctx, x + 1, y + 1, w - 2, h - 2, radius);
        ctx.stroke();
      } else {
        ctx.strokeRect(x + 1, y + 1, Math.max(1, w - 2), Math.max(1, h - 2));
      }
      ctx.restore();
    }
  }

  smoothstep(t) {
    const x = clamp(t, 0, 1);
    return x * x * (3 - 2 * x);
  }

  roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    ctx.lineTo(x + rr, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.closePath();
  }

  applySoftCollisions(dt) {
    if (!this.motionEnabled || !this.graphics.backgroundCollision || this.pieces.length < 2) {
      for (const piece of this.pieces) {
        piece.collisionVX = 0;
        piece.collisionVY = 0;
        const easeBack = Math.min(1, dt * 5.5);
        piece.collisionX += (0 - piece.collisionX) * easeBack;
        piece.collisionY += (0 - piece.collisionY) * easeBack;
      }
      return;
    }

    const active = this.pieces.filter((piece, index) => piece.visible && this.isInteractivePiece(piece, index));
    this.collisionFrame = (this.collisionFrame + 1) % 3;
    if (this.collisionFrame !== 0) {
      for (const piece of active) this.stepCollisionVelocity(piece, dt);
      return;
    }

    const forces = this.collisionForces;
    forces.length = active.length;
    for (let i = 0; i < active.length; i += 1) {
      forces[i] ??= { x: 0, y: 0 };
      forces[i].x = 0;
      forces[i].y = 0;
    }

    for (let i = 0; i < active.length; i += 1) {
      const a = active[i];
      const ax = a.x + a.size * 0.5 + a.mouseX + a.collisionX;
      const ay = a.y + a.size * 0.5 + a.mouseY + a.collisionY;
      for (let j = i + 1; j < active.length; j += 1) {
        const b = active[j];
        const bx = b.x + b.size * 0.5 + b.mouseX + b.collisionX;
        const by = b.y + b.size * 0.5 + b.mouseY + b.collisionY;
        let dx = ax - bx;
        let dy = ay - by;
        let dist = Math.hypot(dx, dy);
        if (dist < 0.001) {
          const angle = rand(0, Math.PI * 2);
          dx = Math.cos(angle);
          dy = Math.sin(angle);
          dist = 1;
        }
        const minDist = (a.size + b.size) * 0.30;
        if (dist >= minDist) continue;
        const overlap = (minDist - dist) / minDist;
        const push = overlap * overlap * 34;
        const nx = dx / dist;
        const ny = dy / dist;
        forces[i].x += nx * push;
        forces[i].y += ny * push * 0.42;
        forces[j].x -= nx * push;
        forces[j].y -= ny * push * 0.42;
      }
    }

    for (let i = 0; i < active.length; i += 1) {
      const piece = active[i];
      const force = forces[i];
      piece.collisionVX += force.x * dt;
      piece.collisionVY += force.y * dt;
      this.stepCollisionVelocity(piece, dt);
    }
  }

  stepCollisionVelocity(piece, dt) {
    piece.collisionVX *= Math.max(0, 1 - dt * 8.5);
    piece.collisionVY *= Math.max(0, 1 - dt * 8.5);
    piece.collisionX += piece.collisionVX;
    piece.collisionY += piece.collisionVY;
    const easeBack = Math.min(1, dt * 2.8);
    piece.collisionX += (0 - piece.collisionX) * easeBack;
    piece.collisionY += (0 - piece.collisionY) * easeBack;
    piece.collisionX = clamp(piece.collisionX, -42, 42);
    piece.collisionY = clamp(piece.collisionY, -18, 18);
  }

  isNearLargePiece(piece) {
    // Canvas 版的混合式震動：遠景/小方塊只吃整層震動，
    // 近景大方塊才額外有自己的 offset，保留原 DOM 版的衝擊感但避免全部逐顆震。
    return piece.visible && piece.layer === 'near' && piece.size >= 112;
  }

  releaseLargePieceShake(piece, dt) {
    piece.shake = Math.max(0, piece.shake - dt * 16);
    piece.impactV = 0;
    piece.impactY += (0 - piece.impactY) * Math.min(1, dt * 8);
    return { x: 0, y: 0, r: 0 };
  }

  getLargePieceShakeOffset(piece, dt) {
    if (!this.isNearLargePiece(piece)) return this.releaseLargePieceShake(piece, dt);

    const spring = 46;
    const damping = 9.8;
    if (Math.abs(piece.impactY) > 0.04 || Math.abs(piece.impactV) > 0.04) {
      piece.impactV += -piece.impactY * spring * dt;
      piece.impactV *= Math.max(0, 1 - damping * dt);
      piece.impactY += piece.impactV * dt;
    } else {
      piece.impactY = 0;
      piece.impactV = 0;
    }

    piece.shake = Math.max(0, piece.shake - dt * 13.5);
    const amount = piece.shake;
    return {
      x: rand(-amount, amount) * 0.35,
      y: piece.impactY + rand(-amount, amount) * 0.18,
      r: rand(-amount * 0.08, amount * 0.08),
    };
  }

  updateTrailVector(piece, renderX, renderY, trail, dt) {
    const frameDt = Math.max(dt, 1 / 120);
    const vx = (renderX - piece.prevRenderX) / frameDt;
    const vy = (renderY - piece.prevRenderY) / frameDt;
    piece.prevRenderX = renderX;
    piece.prevRenderY = renderY;
    const speed = Math.hypot(vx, vy);
    const fallbackX = -Math.sin(piece.driftPhase) * 0.18;
    const fallbackY = 1;
    const dirX = speed > 3 ? -vx / speed : fallbackX;
    const dirY = speed > 3 ? -vy / speed : fallbackY;
    const layerScale = piece.layer === 'near' ? 1.15 : piece.layer === 'mid' ? 1 : 0.72;
    const speedScale = clamp(speed / 110, 0.45, 1.85);
    const distance = piece.size * (0.12 + trail * 0.070) * speedScale * layerScale;
    const targetX = dirX * distance;
    const targetY = dirY * distance;
    const ease = Math.min(1, dt * 12);
    piece.trailVX += (targetX - piece.trailVX) * ease;
    piece.trailVY += (targetY - piece.trailVY) * ease;
  }

  pickSpawnX(size, laneIndex = null) {
    const laneCount = clamp(Math.floor(this.width / 260), 3, 6);
    const index = laneIndex == null ? this.spawnLaneCursor++ : laneIndex;
    const lane = ((index % laneCount) + laneCount) % laneCount;
    const laneW = this.width / laneCount;
    const padding = Math.min(42, laneW * 0.16);
    const minX = lane * laneW + padding - size * 0.50;
    const maxX = (lane + 1) * laneW - padding - size * 0.50;
    return clamp(rand(minX, maxX), -size * 0.55, this.width - size * 0.45);
  }

  pickRecycleY(size) {
    const cycle = this.recycleCursor++;
    const stagger = (cycle % 7) / 6;
    const nearBottom = 28 + stagger * 92;
    const extra = rand(0, Math.min(72, size * 0.42));
    return this.height + nearBottom + extra;
  }

  recyclePiece(piece) {
    const layer = LAYERS.find(item => item.name === piece.layer) || LAYERS[0];
    piece.type = choice(PIECES);
    piece.size = rand(layer.size[0], layer.size[1]);
    piece.x = this.pickSpawnX(piece.size);
    piece.y = this.pickRecycleY(piece.size);
    piece.speed = rand(layer.speed[0], layer.speed[1]);
    piece.trailBase = rand(layer.trail[0], layer.trail[1]);
    piece.drift = rand(layer.drift[0], layer.drift[1]);
    piece.driftPhase = rand(0, Math.PI * 2);
    piece.driftSpeed = rand(0.045, 0.13);
    piece.rot = rand(-16, 16);
    piece.rotSpeed = rand(-2.5, 2.5);
    piece.mouseX = 0;
    piece.mouseY = 0;
    piece.collisionX = 0;
    piece.collisionY = 0;
    piece.collisionVX = 0;
    piece.collisionVY = 0;
    piece.hoverGlow = 0;
    piece.comboGlow = 0;
    piece.glow = 0;
    piece.trailBoost = 0;
    piece.baseOpacity = rand(layer.opacity[0], layer.opacity[1]);
    piece.spawnAlpha = 0;
    piece.spawnFadeDuration = rand(0.72, 1.08);
  }

  releaseMouseOffset(piece, dt) {
    const easeBack = Math.min(1, dt * 4.2);
    piece.mouseX += (0 - piece.mouseX) * easeBack;
    piece.mouseY += (0 - piece.mouseY) * easeBack;
    piece.hoverGlow = Math.max(0, piece.hoverGlow - dt * 42);
    return { contact: false };
  }

  getMouseOffset(piece, dt) {
    if (!this.mouse.active) {
      piece.mouseX += (0 - piece.mouseX) * Math.min(1, dt * 3.2);
      piece.mouseY += (0 - piece.mouseY) * Math.min(1, dt * 3.2);
      return { contact: false };
    }
    const cx = piece.x + piece.size / 2;
    const cy = piece.y + piece.size / 2;
    const dx = this.mouse.x - cx;
    const dy = this.mouse.y - cy;
    const dist = Math.max(1, Math.hypot(dx, dy));
    const globalPull = 0.028 * piece.layerMouse;
    const nearRadius = Math.max(360, piece.size * 1.75 + 210);
    const nearPower = clamp(1 - dist / nearRadius, 0, 1);
    const pull = globalPull + nearPower * 0.185 * piece.layerMouse;
    const maxPull = piece.layer === 'near' ? 72 : piece.layer === 'mid' ? 48 : 26;
    const targetX = clamp(dx * pull, -maxPull, maxPull);
    const targetY = clamp(dy * pull, -maxPull * 0.80, maxPull * 0.80);
    const ease = Math.min(1, dt * 7.2);
    piece.mouseX += (targetX - piece.mouseX) * ease;
    piece.mouseY += (targetY - piece.mouseY) * ease;

    // DOM 版是碰到整個 .bg-piece 的 hitbox 就會明顯發光；Canvas 版用
    // 稍大的圓形 hitbox 近似，避免滑鼠明明碰到外框卻沒觸發。
    const contactRadius = piece.size * 0.92;
    const contactPower = clamp(1 - dist / contactRadius, 0, 1);
    if (contactPower > 0) {
      piece.hoverGlow = Math.max(piece.hoverGlow, 42 + contactPower * 62);
      piece.trailBoost = Math.max(piece.trailBoost, 1.16 + contactPower * 1.52);
    }
    return { contact: contactPower > 0.015 };
  }

  reactToAttack(lines = 0) {
    if (!this.root || lines <= 0 || !this.graphics.backgroundBlocks || !this.graphics.screenShake) return;
    const now = performance.now();
    if (this.lastAttackReactAt && now - this.lastAttackReactAt < 72) return;
    this.lastAttackReactAt = now;
    const strength = clamp(lines, 1, 16);
    const quality = getEffectsQuality(this.graphics);
    const shake = 1.4 + strength * 0.70;
    const impact = 88 + strength * 36;
    const glow = (14 + strength * 2.4) * quality.glowMultiplier;

    // Hybrid attack feedback:
    // 1) whole canvas layer gives the cheap global impact
    // 2) only large foreground pieces get individual offsets like the old DOM version
    this.globalShake = Math.max(this.globalShake, shake * 0.58 * quality.glowMultiplier);
    this.globalImpactV += impact * 0.58;
    this.globalGlow = Math.max(this.globalGlow, glow * 0.72);
    this.speedBoost = Math.max(this.speedBoost, clamp(strength * 0.018, 0.08, 0.42));

    if (lines >= 4) this.pulse('bg-pulse', 520);
    if (quality.particleMultiplier <= 0) return;
    let touched = 0;
    const maxTouches = quality.level === 'ultra' ? 18 : quality.level === 'high' ? 12 : quality.level === 'medium' ? 7 : 4;
    for (let i = 0; i < this.pieces.length && touched < maxTouches; i += 1) {
      const piece = this.pieces[i];
      if (!this.isNearLargePiece(piece) || !this.isOnScreen(piece, 80)) continue;
      const sizeScale = clamp((piece.size - 96) / 76, 0.35, 1.15);
      piece.shake = Math.max(piece.shake, shake * sizeScale);
      piece.impactV += impact * sizeScale;
      piece.glow = Math.max(piece.glow, glow * sizeScale);
      piece.trailBoost = Math.max(piece.trailBoost, (0.36 + strength * 0.038) * quality.trailMultiplier);
      touched += 1;
    }
  }

  reactToCombo(combo = 0) {
    if (!this.root || combo <= 0 || !this.graphics.backgroundBlocks || !this.graphics.glowEffects) return;
    this.speedBoost = Math.max(this.speedBoost, clamp(combo * 0.075, 0.18, 0.90));
    const active = this.pieces.filter((piece) => piece.visible);
    const count = clamp(Math.ceil(combo / 2), 1, 7);
    for (let n = 0; n < count && active.length; n += 1) {
      const piece = active[Math.floor(Math.random() * active.length)];
      piece.comboGlow = Math.max(piece.comboGlow, 14 + combo * 1.7);
      piece.trailBoost = Math.max(piece.trailBoost, 0.92 + combo * 0.095);
    }
  }

  reactToB2B(count = 0) {
    if (!this.root || count <= 1 || !this.graphics.backgroundBlocks || !this.graphics.glowEffects) return;
    const active = this.pieces.filter((piece) => piece.visible);
    const samples = Math.min(active.length, 10);
    for (let i = 0; i < samples; i += 1) {
      const piece = active[(i * 7 + count) % active.length];
      piece.comboGlow = Math.max(piece.comboGlow, 18 + Math.min(16, count * 2.5));
      piece.trailBoost = Math.max(piece.trailBoost, 1.05);
    }
  }

  reactToPerfectClear() {
    if (!this.root || !this.graphics.backgroundBlocks || !this.graphics.glowEffects) return;
    this.globalGlow = Math.max(this.globalGlow, 46);
    this.globalImpactV += this.graphics.screenShake ? 620 : 0;
    this.globalShake = Math.max(this.globalShake, this.graphics.screenShake ? 6 : 0);
    const quality = getEffectsQuality(this.graphics);
    let touched = 0;
    const maxTouches = quality.level === 'ultra' ? 18 : quality.level === 'high' ? 12 : quality.level === 'medium' ? 8 : 4;
    for (const piece of this.pieces) {
      if (!piece.visible || touched >= maxTouches) continue;
      if (!this.isNearLargePiece(piece) && touched > 6) continue;
      piece.comboGlow = 38;
      piece.trailBoost = 1.45;
      if (this.isNearLargePiece(piece)) {
        piece.impactV += this.graphics.screenShake ? 420 : 0;
        piece.shake = Math.max(piece.shake, this.graphics.screenShake ? 5 : 0);
      }
      touched += 1;
    }
    this.pulse('bg-perfect-clear', 900);
  }

  attractToPoint(x, y, strength = 0.6, radius = 260) {
    if (!this.root || !this.motionEnabled || !this.graphics.backgroundMouseInteraction) return;
    this.buttonAttractor = {
      x,
      y,
      strength: clamp(strength, 0, 1.6),
      radius: clamp(radius, 80, 520),
      ttl: 0.32,
    };
  }

  applyButtonAttractor(piece, dt) {
    const attractor = this.buttonAttractor;
    if (!attractor || attractor.ttl <= 0) return;
    const cx = piece.x + piece.size / 2 + piece.mouseX + piece.collisionX;
    const cy = piece.y + piece.size / 2 + piece.mouseY + piece.collisionY;
    const dx = attractor.x - cx;
    const dy = attractor.y - cy;
    const dist = Math.max(1, Math.hypot(dx, dy));
    const power = clamp(1 - dist / attractor.radius, 0, 1);
    if (power <= 0) return;
    const ease = Math.min(1, dt * 9);
    const maxPull = 22 * attractor.strength;
    piece.mouseX += (clamp(dx * 0.035 * attractor.strength * power, -maxPull, maxPull) - piece.mouseX * 0.06) * ease;
    piece.mouseY += (clamp(dy * 0.035 * attractor.strength * power, -maxPull, maxPull) - piece.mouseY * 0.06) * ease;
    piece.hoverGlow = Math.max(piece.hoverGlow, 12 + 26 * power * attractor.strength);
    piece.trailBoost = Math.max(piece.trailBoost, 0.42 + 0.42 * power);
  }

  pulse(className, duration = 900) {
    // Keep the old DOM background radial pulses; they are one pseudo-element on
    // the background layer, not per-piece DOM, so they preserve the original feel
    // without bringing back the expensive block elements.
    if (!this.root || !className) return;
    this.root.classList.remove(className);
    requestAnimationFrame(() => {
      this.root?.classList.add(className);
      window.setTimeout(() => this.root?.classList.remove(className), duration);
    });
  }

  getDebugStats() {
    return {
      bgBlocks: this.pieces.length,
      bgDrawn: this.drawnCount,
      bgTrails: this.trailCount,
      bgCanvas: true,
      bgTargetFps: Math.round(1000 / this.getTargetFrameMs()),
    };
  }
}
