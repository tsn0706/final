import { PIECES } from './pieces.js';

function normalizeSeed(seed) {
  const text = String(seed ?? '').trim();
  return text || createMatchSeed();
}

function xmur3(text) {
  let h = 1779033703 ^ text.length;
  for (let i = 0; i < text.length; i++) {
    h = Math.imul(h ^ text.charCodeAt(i), 3432918353);
    h = (h << 13) | (h >>> 19);
  }
  return function nextHash() {
    h = Math.imul(h ^ (h >>> 16), 2246822507);
    h = Math.imul(h ^ (h >>> 13), 3266489909);
    return (h ^= h >>> 16) >>> 0;
  };
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function createMatchSeed() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  const random = Math.floor(Math.random() * 0xFFFFFFFF).toString(36);
  return `${Date.now().toString(36)}-${random}`;
}

export function createSeededRng(seed) {
  const hash = xmur3(normalizeSeed(seed));
  return mulberry32(hash());
}

export function shuffleWithRng(array, rng) {
  const out = [...array];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

export function createSeededBagGenerator(seed) {
  const normalizedSeed = normalizeSeed(seed);
  const rng = createSeededRng(normalizedSeed);
  const generator = () => shuffleWithRng(PIECES, rng);
  generator.seed = normalizedSeed;
  generator.randomMode = 'shared-seeded-7bag';
  return generator;
}
