export const W = 10;
export const H = 40;
export const VISIBLE_H = 20;

export const COLORS = {
  I: '#60d9ff', O: '#ffe066', T: '#c77dff', S: '#72ef8f', Z: '#ff6b6b', J: '#6c8cff', L: '#ffad5a', G: '#737b8f', ghost: 'rgba(255,255,255,.25)'
};

export const PIECES = ['I', 'O', 'T', 'S', 'Z', 'J', 'L'];

// Coordinates are in a 4x4 local preview box. Rotation index: 0 spawn, 1 right, 2 two, 3 left.
// raw local y grows downward like the canvas preview; shapeCells() converts it once for the board engine.
export const SHAPES = {
  I: [
    [[0,1],[1,1],[2,1],[3,1]],
    [[2,0],[2,1],[2,2],[2,3]],
    [[0,2],[1,2],[2,2],[3,2]],
    [[1,0],[1,1],[1,2],[1,3]],
  ],
  O: [
    [[1,0],[2,0],[1,1],[2,1]],
    [[1,0],[2,0],[1,1],[2,1]],
    [[1,0],[2,0],[1,1],[2,1]],
    [[1,0],[2,0],[1,1],[2,1]],
  ],
  T: [
    [[1,0],[0,1],[1,1],[2,1]],
    [[1,0],[1,1],[2,1],[1,2]],
    [[0,1],[1,1],[2,1],[1,2]],
    [[1,0],[0,1],[1,1],[1,2]],
  ],
  // Standard Guideline/TETR.IO identity:
  // S = green, spawn shape .SS / SS.
  // Z = red,   spawn shape ZZ. / .ZZ
  // J = blue,  spawn shape J.. / JJJ
  // L = orange,spawn shape ..L / LLL
  S: [
    [[1,0],[2,0],[0,1],[1,1]],
    [[1,0],[1,1],[2,1],[2,2]],
    [[1,1],[2,1],[0,2],[1,2]],
    [[0,0],[0,1],[1,1],[1,2]],
  ],
  Z: [
    [[0,0],[1,0],[1,1],[2,1]],
    [[2,0],[1,1],[2,1],[1,2]],
    [[0,1],[1,1],[1,2],[2,2]],
    [[1,0],[0,1],[1,1],[0,2]],
  ],
  J: [
    [[0,0],[0,1],[1,1],[2,1]],
    [[1,0],[2,0],[1,1],[1,2]],
    [[0,1],[1,1],[2,1],[2,2]],
    [[1,0],[1,1],[0,2],[1,2]],
  ],
  L: [
    [[2,0],[0,1],[1,1],[2,1]],
    [[1,0],[1,1],[1,2],[2,2]],
    [[0,1],[1,1],[2,1],[0,2]],
    [[0,0],[1,0],[1,1],[1,2]],
  ]
};

export function normRot(rot = 0) {
  return ((rot % 4) + 4) % 4;
}

export function shapeCells(piece, rot = 0) {
  const raw = SHAPES[piece][normRot(rot)];
  // Board coordinates use y=0 as bottom and larger y as upward.
  // IMPORTANT: use a fixed local box per piece instead of minY+maxY normalization.
  // The old normalization shifted the rotation origin between states, so SRS kicks
  // were being applied to the wrong center. That made T/S/Z/J/L spins jump upward
  // instead of rotating into slots.
  // JLSTZ/T rotate inside a fixed 3x3 box, I inside 4x4, O inside 2x2.
  const boxTop = piece === 'I' ? 3 : (piece === 'O' ? 1 : 2);
  return raw.map(([bx, by]) => [bx, boxTop - by]);
}

export function blocks(piece, x, y, rot) {
  return shapeCells(piece, rot).map(([bx, by]) => [x + bx, y + by]);
}

export function makeBag() {
  const bag = [...PIECES];
  for (let i = bag.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [bag[i], bag[j]] = [bag[j], bag[i]];
  }
  return bag;
}

// IMPORTANT: Kick coordinates below are board-space offsets: +x right, +y up.
// JLSTZ use normal Guideline SRS for CW/CCW. TETR.IO SRS+ mainly changes the I-piece kicks.
export const JLSTZ_CW_CCW_KICKS = {
  // Standard Guideline SRS wall kicks from TetrisWiki for J/L/S/T/Z.
  // Board-space offsets: +x right, +y up.
  // 180 rotation is intentionally kept separately below.
  '0>1': [[0,0],[-1,0],[-1,1],[0,-2],[-1,-2]],
  '1>0': [[0,0],[1,0],[1,-1],[0,2],[1,2]],
  '1>2': [[0,0],[1,0],[1,-1],[0,2],[1,2]],
  '2>1': [[0,0],[-1,0],[-1,1],[0,-2],[-1,-2]],
  '2>3': [[0,0],[1,0],[1,1],[0,-2],[1,-2]],
  '3>2': [[0,0],[-1,0],[-1,-1],[0,2],[-1,2]],
  '3>0': [[0,0],[-1,0],[-1,-1],[0,2],[-1,2]],
  '0>3': [[0,0],[1,0],[1,1],[0,-2],[1,-2]],
};

// Standard Guideline SRS wall kicks from TetrisWiki for the I-piece.
// This replaces the previous SRS+ mirrored I kicks for CW/CCW only.
// 180 rotation is intentionally kept separately below.
export const I_SRS_PLUS_KICKS = {
  // I-piece uses the 4x4-box identity the user described:
  // 0 = upper 2nd horizontal row, 1 = right 2nd vertical column,
  // 2 = lower 2nd horizontal row, 3 = left 2nd vertical column.
  // Therefore, when a vertical I rotates into target state 0, upward tests are tried
  // before side tests; when it rotates into target state 2, downward tests are tried first.
  // Board-space offsets: +x right, +y up.
  '0>1': [[0,0],[-2,0],[1,0],[-2,-1],[1,2]],
  '1>0': [[0,0],[0,1],[0,2],[2,0],[-1,0],[2,1],[-1,-2]],
  '1>2': [[0,0],[0,-1],[0,-2],[-1,0],[2,0],[-1,2],[2,-1]],
  '2>1': [[0,0],[1,0],[-2,0],[1,-2],[-2,1]],
  '2>3': [[0,0],[2,0],[-1,0],[2,1],[-1,-2]],
  '3>2': [[0,0],[0,-1],[0,-2],[-2,0],[1,0],[-2,-1],[1,2]],
  '3>0': [[0,0],[0,1],[0,2],[1,0],[-2,0],[1,-2],[-2,1]],
  '0>3': [[0,0],[-1,0],[2,0],[-1,2],[2,-1]],
};

// TETR.IO default 180 kicks for J/L/S/Z/T. This is intentionally NOT SRS-X.
// It is conservative: many tests go upward; horizontal-only tests are late; East<->West has no downward kick.
export const JLSTZ_180_KICKS = {
  '0>2': [[0,0],[0,1],[1,1],[-1,1],[1,0],[-1,0]],
  '2>0': [[0,0],[0,-1],[-1,-1],[1,-1],[-1,0],[1,0]],
  '1>3': [[0,0],[1,0],[1,2],[1,1],[0,2],[0,1]],
  '3>1': [[0,0],[-1,0],[-1,2],[-1,1],[0,2],[0,1]],
};

// I 180 uses the same conservative structure, with a couple of wider horizontal fallback tests.
// This keeps 180 useful without turning it into SRS-X-style powerful 180 movement.
export const I_180_KICKS = {
  '0>2': [[0,0],[0,1],[1,1],[-1,1],[1,0],[-1,0],[2,0],[-2,0]],
  '2>0': [[0,0],[0,-1],[-1,-1],[1,-1],[-1,0],[1,0],[-2,0],[2,0]],
  '1>3': [[0,0],[1,0],[1,2],[1,1],[0,2],[0,1],[2,0]],
  '3>1': [[0,0],[-1,0],[-1,2],[-1,1],[0,2],[0,1],[-2,0]],
};

export const O_KICKS = {
  '0>1': [[0,0]], '1>2': [[0,0]], '2>3': [[0,0]], '3>0': [[0,0]],
  '1>0': [[0,0]], '2>1': [[0,0]], '3>2': [[0,0]], '0>3': [[0,0]],
  '0>2': [[0,0]], '2>0': [[0,0]], '1>3': [[0,0]], '3>1': [[0,0]],
};

export function getKickTable(piece, from, to) {
  const key = `${normRot(from)}>${normRot(to)}`;
  const delta = (normRot(to) - normRot(from) + 4) % 4;
  if (piece === 'O') return O_KICKS[key] || [[0,0]];
  if (delta === 2) return (piece === 'I' ? I_180_KICKS : JLSTZ_180_KICKS)[key] || [[0,0]];
  if (piece === 'I') return I_SRS_PLUS_KICKS[key] || [[0,0]];
  return JLSTZ_CW_CCW_KICKS[key] || [[0,0]];
}
