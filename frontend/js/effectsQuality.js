export const EFFECT_QUALITY_LEVELS = ['ultra', 'high', 'medium', 'low', 'off'];

export const EFFECT_QUALITY = {
  ultra: {
    multiplier: 1.0,
    particleMultiplier: 1.0,
    trailMultiplier: 1.0,
    glowMultiplier: 1.0,
    lifetimeMultiplier: 1.0,
    updateFps: 60,
    attackShakeMultiplier: 1.0,
    allClearGridMultiplier: 1.0,
  },
  high: {
    multiplier: 0.75,
    particleMultiplier: 0.75,
    trailMultiplier: 0.75,
    glowMultiplier: 0.9,
    lifetimeMultiplier: 0.92,
    updateFps: 45,
    attackShakeMultiplier: 0.75,
    allClearGridMultiplier: 0.75,
  },
  medium: {
    multiplier: 0.5,
    particleMultiplier: 0.5,
    trailMultiplier: 0.5,
    glowMultiplier: 0.7,
    lifetimeMultiplier: 0.82,
    updateFps: 30,
    attackShakeMultiplier: 0.5,
    allClearGridMultiplier: 0.5,
  },
  low: {
    multiplier: 0.25,
    particleMultiplier: 0.25,
    trailMultiplier: 0.25,
    glowMultiplier: 0.45,
    lifetimeMultiplier: 0.68,
    updateFps: 24,
    attackShakeMultiplier: 0.25,
    allClearGridMultiplier: 0.25,
  },
  off: {
    multiplier: 0,
    particleMultiplier: 0,
    trailMultiplier: 0,
    glowMultiplier: 0,
    lifetimeMultiplier: 0,
    updateFps: 0,
    attackShakeMultiplier: 0,
    allClearGridMultiplier: 0,
  },
};

export function normalizeEffectQuality(value, fallback = 'high') {
  return EFFECT_QUALITY_LEVELS.includes(value) ? value : fallback;
}

export function getEffectsQuality(graphics = {}) {
  const level = normalizeEffectQuality(graphics.effectsQuality ?? graphics.attackEffects ?? 'high');
  return { level, ...EFFECT_QUALITY[level] };
}

export function scaleParticleCount(baseCount, graphics = {}, options = {}) {
  const quality = getEffectsQuality(graphics);
  if (quality.particleMultiplier <= 0) return 0;
  const min = Number(options.min ?? 1);
  const max = Number(options.max ?? Infinity);
  return Math.max(min, Math.min(max, Math.round(baseCount * quality.particleMultiplier)));
}

export function scaleEffectValue(baseValue, graphics = {}, key = 'multiplier') {
  const quality = getEffectsQuality(graphics);
  return baseValue * (quality[key] ?? quality.multiplier ?? 1);
}

export function scaleEffectDuration(baseDuration, graphics = {}) {
  const quality = getEffectsQuality(graphics);
  return Math.max(80, baseDuration * (quality.lifetimeMultiplier ?? 1));
}

export function getEffectsUpdateFps(graphics = {}) {
  return Math.max(0, getEffectsQuality(graphics).updateFps || 0);
}

export function scaleAllClearGridCount(baseCount, graphics = {}, options = {}) {
  const quality = getEffectsQuality(graphics);
  if (quality.allClearGridMultiplier <= 0) return 0;
  const min = Number(options.min ?? 1);
  const max = Number(options.max ?? Infinity);
  return Math.max(min, Math.min(max, Math.round(baseCount * quality.allClearGridMultiplier)));
}
