import { W, H, blocks } from './pieces.js';

const AI_MOVES_DEBUG_KEY = 'headtris.debug.aiMoves';
const DEBUG_AI_MOVES = (() => {
  try {
    return localStorage.getItem(AI_MOVES_DEBUG_KEY) === 'true';
  } catch {
    return false;
  }
})();

// 這是永久 debug 系統，未來新增 AI profile 時也應該使用這套 log，不要直接刪除。
// Keep AI decision and placement logging centralized instead of adding scattered console.debug calls.
function logAiDecision({ ai, snapshot, action, source = 'builtin', value = null }) {
  if (!DEBUG_AI_MOVES) return;
  console.debug('[AI DECISION]', {
    ai,
    source: action?.source || source,
    hold: !!action?.hold,
    rotation: Number(action?.rotation ?? action?.rot ?? 0),
    x: Number(action?.x ?? 0),
    operations: action?.operations || [],
    value: action?.value ?? value,
    piece: action?.piece || snapshot?.current?.piece || null,
  });
}

function logAiMoveResult({ ai, snapshot, action, result }) {
  if (!DEBUG_AI_MOVES) return;
  console.debug('[AI MOVE RESULT]', {
    ai,
    piece: action?.piece || snapshot?.current?.piece || null,
    action,
    result,
  });
}

function isFullPolicyDebugEnabled() {
  return typeof window !== 'undefined' && window.headtris?.debug?.aiMoves === true;
}

function pushPolicyDebugSummary(summary) {
  if (typeof window === 'undefined') return;
  if (!Array.isArray(window.policyDebugLogs)) window.policyDebugLogs = [];
  window.policyDebugLogs.push(summary);
  if (window.policyDebugLogs.length > 100) {
    window.policyDebugLogs.splice(0, window.policyDebugLogs.length - 100);
  }
}

function buildPolicyV2Summary(snapshot, action, { isLegal, reason }) {
  return {
    piece: action?.piece || snapshot?.current?.piece || null,
    x: Number(action?.x ?? 0),
    rotation: Number(action?.rotation ?? action?.rot ?? 0),
    operations: Array.isArray(action?.operations) ? [...action.operations] : [],
    value: action?.value ?? null,
    isLegal,
    reason,
  };
}

function logPolicyV2Summary(snapshot, action, result, reason) {
  const summary = buildPolicyV2Summary(snapshot, action, {
    isLegal: result !== null,
    reason,
  });
  pushPolicyDebugSummary(summary);
  const log = summary.isLegal ? console.debug : console.error;
  log('[POLICY V2 SUMMARY]', summary);
}

function buildPolicyV2IllegalActionDiagnostic(snapshot, action) {
  const hold = !!action?.hold;
  const piece = hold ? (snapshot?.hold || snapshot?.queue?.[0] || null) : (snapshot?.current?.piece || null);
  const predictedRotation = Number(action?.rotation ?? action?.rot ?? 0);
  const predictedX = Number(action?.x ?? 0);
  const legalPlacements = piece ? enumerateGroundedPlacements(snapshot, piece, hold) : [];
  const sameRotationPlacements = legalPlacements.filter((placement) => placement.rotation === predictedRotation);
  const sameRotationLegalX = Array.from(new Set(sameRotationPlacements.map((placement) => placement.x)))
    .sort((a, b) => a - b);

  return {
    currentPiece: snapshot?.current?.piece || null,
    predicted: {
      hold,
      rotation: predictedRotation,
      x: predictedX,
    },
    snapshotCurrent: snapshot?.current ? {
      x: snapshot.current.x,
      y: snapshot.current.y,
      rot: snapshot.current.rot,
    } : null,
    evaluatedPiece: piece,
    legalPlacementCount: legalPlacements.length,
    sameRotationLegalX,
    legalPlacementsFirst20: legalPlacements.slice(0, 20),
    predictedXInSameRotationLegalX: sameRotationLegalX.includes(predictedX),
    predictedRotationHasAnyLegalPlacement: sameRotationPlacements.length > 0,
  };
}

function logPolicyV2IllegalActionDiagnostic(snapshot, action, game) {
  if (!isFullPolicyDebugEnabled()) return;
  console.error('[POLICY V2 ILLEGAL ACTION]', {
    action,
    snapshot,
    gameCurrent: game?.current ? { ...game.current } : null,
    diagnostic: buildPolicyV2IllegalActionDiagnostic(snapshot, action),
  });
}

function logPolicyV2ResponseDiagnostic(snapshot, data, action, game) {
  if (!isFullPolicyDebugEnabled()) return;
  console.debug('[POLICY V2 RESPONSE DEBUG]', {
    snapshotCurrent: snapshot?.current || null,
    data: {
      hold: data?.hold,
      rotation: data?.rotation,
      x: data?.x,
      operations: data?.operations,
      value: data?.value,
    },
    frontPredictedAction: action,
    gameCurrent: game?.current ? { ...game.current } : null,
  });
}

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
    this.lastBuiltinValue = null;
  }

  update(dt, game, opponent, onResult) {
    if (!this.enabled || game.dead || this.failed) return;
    this.acc += dt;
    const interval = 1000 / Math.max(0.1, this.pps);
    if (this.acc < interval) return;
    this.acc = 0;

    if (this.profileKind === 'cold-clear-api' || this.profileKind === 'policy-v2-api') {
      const snapshot = game.snapshot();
      this.decideRemote(snapshot, game)
        .then(action => {
          if (!action) {
            if (this.lastDecisionError === 'cold_clear_dead') game.dead = true;
            return;
          }
          if (game.dead) return;
          logAiDecision({ ai: this.profileKind, snapshot, action, source: action.source });
          const result = game.forcePlacement(action);
          if (this.profileKind === 'policy-v2-api') {
            logPolicyV2Summary(snapshot, action, result, result === null ? 'forcePlacement:null' : 'ok');
          }
          if (result === null && this.profileKind === 'policy-v2-api') {
            logPolicyV2IllegalActionDiagnostic(snapshot, action, game);
            this.failed = true;
            this.lastDecisionError = 'invalid_policy_move';
            return;
          }
          logAiMoveResult({ ai: this.profileKind, snapshot, action, result });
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

    const snapshot = game.snapshot();
    const action = this.decide(snapshot);
    if (!action) return;
    logAiDecision({ ai: this.profileKind, snapshot, action, source: 'builtin', value: this.lastBuiltinValue });
    const result = game.forcePlacement(action);
    logAiMoveResult({ ai: this.profileKind, snapshot, action, result });
    if (result) onResult(game, opponent, result);
  }

  async decideRemote(snapshot, game = null) {
    if (this.pendingRemote) return null;
    this.pendingRemote = true;
    try {
      this.lastDecisionError = null;
      this.lastUnmappedDebug = null;
      const isPolicyV2 = this.profileKind === 'policy-v2-api';
      const response = await fetch('/api/ai/decide', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind: isPolicyV2 ? 'policy-v2' : 'cold-clear', snapshot }),
      });
      const data = await response.json().catch(() => ({}));
      if (data?.dead) {
        this.lastDecisionError = 'cold_clear_dead';
        return null;
      }
      if (!response.ok || !data.ok) throw new Error(data.error || `HTTP ${response.status}`);
      if (isPolicyV2) {
        const rotation = Number(data.rotation);
        const x = Number(data.x);
        const action = {
          hold: !!data.hold,
          rotation: Number.isFinite(rotation) ? rotation : 0,
          x: Number.isFinite(x) ? x : 3,
          source: 'policy-v2',
          operations: data.operations || [],
          value: data.value,
          debug_start_x: data.debug_start_x,
          debug_start_rot: data.debug_start_rot,
          debug_target_x: data.debug_target_x,
          debug_target_rot: data.debug_target_rot,
        };
        logPolicyV2ResponseDiagnostic(snapshot, data, action, game);
        return action;
      }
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
    this.lastBuiltinValue = Number.isFinite(bestScore) ? bestScore : null;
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
