import { $ } from './dom.js';
import { W, blocks } from './pieces.js';
import { getEffectsQuality } from './effectsQuality.js';
import { effectsCanvas } from './effectsCanvas.js';

const DISPLAY_ROWS = 23;

const boardFxState = new WeakMap();

export function playBoardFx(prefix, cls) {
  const g = window.headtrisSettings?.graphics;
  if ((cls === 'fx-attack' || cls === 'fx-damage') && getEffectsQuality(g).level === 'off') return;
  if ((cls === 'fx-attack' || cls === 'fx-damage') && g?.screenShake === false) return;
  const canvas = $(`${prefix}-board`);
  const shell = canvas && canvas.closest('.board-shell');
  if (!shell) return;

  // Attack can happen in bursts. Avoid forced layout (`offsetWidth`) on every hit;
  // restarting animations this way was one of the largest attack-frame spikes.
  const now = performance.now();
  const key = `${cls}At`;
  const state = boardFxState.get(shell) || {};
  if (state[key] && now - state[key] < 72) return;
  state[key] = now;

  shell.classList.add(cls);
  clearTimeout(state[`${cls}Timer`]);
  state[`${cls}Timer`] = setTimeout(() => shell.classList.remove(cls), 380);
  boardFxState.set(shell, state);
}

export function playTSpinReadyFx(prefix, game) {
  const g = window.headtrisSettings?.graphics;
  if (getEffectsQuality(g).level === 'off') return;
  if (!game?.current || game.current.piece !== 'T') return;
  const canvas = $(`${prefix}-board`);
  if (!canvas) return;

  const cell = canvas.offsetWidth / W;
  const rect = canvas.getBoundingClientRect();
  const center = getPieceCenter(game.current);
  const x = rect.left + center.x * cell;
  const y = rect.top + (DISPLAY_ROWS - center.y) * cell;
  effectsCanvas.playTSpinReady({ x, y, graphics: g });
}


function getPieceCenter(pieceState) {
  const cells = blocks(pieceState.piece, pieceState.x, pieceState.y, pieceState.rot);
  const sum = cells.reduce((acc, [x, y]) => {
    acc.x += x + 0.5;
    acc.y += y + 0.5;
    return acc;
  }, { x: 0, y: 0 });
  return { x: sum.x / cells.length, y: sum.y / cells.length };
}
