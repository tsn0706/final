import { W, H, blocks } from './pieces.js';

export class BotController {
  constructor() {
    this.enabled = true;
    this.pps = 1.5;
    this.acc = 0;
    this.profileKind = 'builtin-basic';
    this.pendingRemote = false;
    this.remoteErrorShown = false;
    this.failed = false;
    this.lastDecisionError = null;
    this.lastUnmappedDebug = null;
  }

  update(dt, game, opponent, onResult) {
    if (!this.enabled || game.dead || this.failed) return;
    this.acc += dt;
    const interval = 1000 / Math.max(0.1, this.pps);
    if (this.acc < interval) return;
    this.acc = 0;

    if (this.profileKind === 'cold-clear-api') {
      this.decideRemote(game.snapshot(), game)
        .then(action => {
          if (!action) {
            if (this.lastDecisionError === 'cold_clear_dead') game.dead = true;
            return;
          }
          if (game.dead) return;
          const result = game.forcePlacement(action);
          if (result) onResult(game, opponent, result);
        })
        .catch(err => {
          // Strict mode: do NOT silently fall back to the built-in AI.
          // If Cold Clear is broken/mismapped, we want to see it immediately instead of
          // thinking the wrong placement came from Cold Clear.
          if (!this.remoteErrorShown) {
            console.error('[Cold Clear] move failed. Built-in fallback is disabled for debugging:', err);
            this.remoteErrorShown = true;
          }
        });
      return;
    }

    const action = this.decide(game.snapshot());
    if (!action) return;
    const result = game.forcePlacement(action);
    if (result) onResult(game, opponent, result);
  }

  async decideRemote(snapshot) {
    if (this.pendingRemote) return null;
    this.pendingRemote = true;
    try {
      this.lastDecisionError = null;
      this.lastUnmappedDebug = null;
      const response = await fetch('/api/ai/decide', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind: 'cold-clear', snapshot }),
      });
      const data = await response.json().catch(() => ({}));
      if (data?.dead) {
        this.lastDecisionError = 'cold_clear_dead';
        return null;
      }
      if (!response.ok || !data.ok) throw new Error(data.error || `HTTP ${response.status}`);
      const mapped = actionFromExpectedCells(snapshot, data);

      if (!mapped) {
        const unmappedDebug = buildUnmappedDebug(snapshot, data);
        console.error(
          '[Cold Clear] unmapped placement FULL',
          JSON.stringify(unmappedDebug, null, 2)
        );

        this.failed = true;
        this.lastDecisionError = 'cold_clear_unmapped_placement';
        this.lastUnmappedDebug = unmappedDebug;
        return null;
      }
      console.debug('[Cold Clear] mapped move', {
        hold: mapped.hold,
        piece: mapped.piece,
        x: mapped.x,
        y: mapped.y,
        rotation: mapped.rotation,
        expectedCells: data.expectedCells,
        nodes: data.nodes,
        depth: data.depth,
      });
      return mapped;
    } finally {
      this.pendingRemote = false;
    }
  }

  decide(snapshot) {
    const candidates = enumeratePlacements(snapshot);
    let best = null;
    let bestScore = -Infinity;
    for (const c of candidates) {
      const score = evaluateAfterPlacement(snapshot.board, snapshot.current.piece, c.x, c.rotation);
      if (score > bestScore) {
        bestScore = score;
        best = c;
      }
    }
    return best;
  }
}

function enumeratePlacements(s, piece = null, hold = false) {
  const activePiece = piece || s.current?.piece;
  if (!activePiece) return [];
  const out = [];
  for (let rot = 0; rot < 4; rot++) {
    for (let x = -2; x < W + 2; x++) {
      let y = 22;
      const start = { piece: activePiece, x, y, rot };
      if (!valid(s.board, start)) continue;
      while (valid(s.board, { ...start, y: y - 1 })) y--;
      out.push({ hold, rotation: rot, x, y });
    }
  }
  return out;
}
function enumerateAllPlacements(s, piece = null, hold = false) {
  const activePiece = piece || s.current?.piece;
  if (!activePiece) return [];

  const out = [];

  for (let rot = 0; rot < 4; rot++) {
    for (let x = -3; x < W + 3; x++) {
      for (let y = -3; y < H + 3; y++) {
        const state = { piece: activePiece, x, y, rot };
        if (valid(s.board, state)) {
          out.push({ hold, rotation: rot, x, y });
        }
      }
    }
  }

  return out;
}

function enumerateGroundedPlacements(s, piece = null, hold = false) {
  const activePiece = piece || s.current?.piece;
  if (!activePiece) return [];

  const out = [];
  for (let rot = 0; rot < 4; rot++) {
    for (let x = -3; x < W + 3; x++) {
      for (let y = -3; y < H + 3; y++) {
        const state = { piece: activePiece, x, y, rot };
        if (valid(s.board, state) && !valid(s.board, { ...state, y: y - 1 })) {
          out.push({ hold, rotation: rot, x, y });
        }
      }
    }
  }
  return out;
}

function actionFromExpectedCells(snapshot, data) {
  const expected = normalizeCells(data.expectedCells);
  const hold = !!data.hold;
  let piece = snapshot.current?.piece;
  if (hold) piece = snapshot.hold || snapshot.queue?.[0];
  const candidates = enumerateGroundedPlacements(snapshot, piece, hold);
  const found = candidates.find(c =>
    normalizeCells(blocks(piece, c.x, c.y, c.rotation)) === expected
  ) || null;
  return found ? { ...found, piece, expectedCells: data.expectedCells, source: 'cold-clear' } : null;
}
function buildUnmappedDebug(snapshot, data) {
  const expected = normalizeCells(data.expectedCells);
  const hold = !!data.hold;

  let piece = snapshot.current?.piece;
  if (hold) piece = snapshot.hold || snapshot.queue?.[0];

  const candidates = enumerateGroundedPlacements(snapshot, piece, hold);

  const nearest = candidates
    .map(c => {
      const cells = blocks(piece, c.x, c.y, c.rotation);
      return {
        hold,
        piece,
        x: c.x,
        y: c.y,
        rotation: c.rotation,
        cells,
        normalized: normalizeCells(cells),
        diff: cellDiffScore(data.expectedCells, cells),
      };
    })
    .sort((a, b) => a.diff - b.diff)
    .slice(0, 8);

  return {
    coldClear: {
      hold: data.hold,
      piece: data.piece,
      x: data.x,
      y: data.y,
      rotation: data.rotation,
      expectedCells: data.expectedCells,
      normalizedExpected: expected,
    },
    headtris: {
      current: snapshot.current,
      hold: snapshot.hold,
      queue: snapshot.queue,
      mappedPiece: piece,
      candidateCount: candidates.length,
      nearestCandidates: nearest,
    },
  };
}

function cellDiffScore(aCells, bCells) {
  const a = new Set((aCells || []).map(([x, y]) => `${Number(x)},${Number(y)}`));
  const b = new Set((bCells || []).map(([x, y]) => `${Number(x)},${Number(y)}`));

  let diff = 0;
  for (const c of a) if (!b.has(c)) diff++;
  for (const c of b) if (!a.has(c)) diff++;
  return diff;
}

function normalizeCells(cells) {
  return (cells || [])
    .map(([x, y]) => `${Number(x)},${Number(y)}`)
    .sort()
    .join('|');
}

function valid(board, state) {
  for (const [x, y] of blocks(state.piece, state.x, state.y, state.rot)) {
    if (x < 0 || x >= W || y < 0 || y >= H) return false;
    if (board[y][x]) return false;
  }
  return true;
}

function evaluateAfterPlacement(board, piece, x, rot) {
  const copy = board.map(r => [...r]);
  let y = 22;
  if (!valid(copy, { piece, x, y, rot })) return -Infinity;
  while (valid(copy, { piece, x, y: y - 1, rot })) y--;
  for (const [bx, by] of blocks(piece, x, y, rot)) copy[by][bx] = piece;
  let lines = 0;
  const kept = [];
  for (let r = 0; r < H; r++) {
    if (copy[r].every(Boolean)) lines++;
    else kept.push(copy[r]);
  }
  while (kept.length < H) kept.push(Array(W).fill(null));
  const heights = columnHeights(kept);
  const aggHeight = heights.reduce((a,b)=>a+b,0);
  const maxHeight = Math.max(...heights);
  const holes = countHoles(kept, heights);
  const bump = heights.slice(0,-1).reduce((sum,h,i)=>sum+Math.abs(h-heights[i+1]),0);
  const wells = countWells(heights);
  return lines * 900 + wells * 10 - holes * 85 - aggHeight * 4 - maxHeight * 12 - bump * 8;
}

function columnHeights(board) {
  const heights = Array(W).fill(0);
  for (let x = 0; x < W; x++) {
    for (let y = H - 1; y >= 0; y--) {
      if (board[y][x]) { heights[x] = y + 1; break; }
    }
  }
  return heights;
}

function countHoles(board, heights) {
  let holes = 0;
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < heights[x]; y++) if (!board[y][x]) holes++;
  }
  return holes;
}

function countWells(heights) {
  let wells = 0;
  for (let x = 0; x < W; x++) {
    const left = x === 0 ? Infinity : heights[x-1];
    const right = x === W - 1 ? Infinity : heights[x+1];
    if (heights[x] + 2 <= left && heights[x] + 2 <= right) wells += Math.min(left, right) - heights[x];
  }
  return wells;
}
