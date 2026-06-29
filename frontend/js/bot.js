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
  if (!isAiMoveDebugEnabled(ai)) return;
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
  if (!isAiMoveDebugEnabled(ai)) return;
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

function isV3CaptureEnabled() {
  return typeof window !== 'undefined' && window.headtris?.debug?.v3Capture === true;
}

function isV3PathCaptureEnabled() {
  return typeof window !== 'undefined' && window.headtris?.debug?.v3PathCapture === true;
}

function isV3DecisionCaptureEnabled() {
  return typeof window !== 'undefined' && window.headtris?.debug?.v3DecisionCapture === true;
}

function isAiMoveDebugEnabled(ai) {
  if (ai === 'policy-v2-api' || ai === 'policy-v3-api' || ai === 'policy-v4-api') {
    return isFullPolicyDebugEnabled();
  }
  return DEBUG_AI_MOVES;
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
    policy: 'policy-v2',
    piece: action?.piece || snapshot?.current?.piece || null,
    hold: !!action?.hold,
    x: Number(action?.x ?? 0),
    y: Number(action?.y ?? 0),
    rotation: Number(action?.rotation ?? action?.rot ?? 0),
    operations: Array.isArray(action?.operations) ? [...action.operations] : [],
    value: action?.value ?? null,
    isLegal,
    reason,
  };
}

function logPolicySummary(policyName, snapshot, action, result, reason) {
  const summary = {
    policy: policyName,
    piece: action?.piece || snapshot?.current?.piece || null,
    hold: !!action?.hold,
    x: Number(action?.x ?? 0),
    y: Number(action?.y ?? 0),
    rotation: Number(action?.rotation ?? action?.rot ?? 0),
    operations: Array.isArray(action?.operations) ? [...action.operations] : [],
    value: action?.value ?? null,
    score: action?.score ?? null,
    candidate_index: action?.candidate_index ?? null,
    candidate_count: action?.candidate_count ?? null,
    isLegal: result !== null,
    reason,
  };
  pushPolicyDebugSummary(summary);
  if (!isFullPolicyDebugEnabled()) return;
  const log = summary.isLegal ? console.debug : console.error;
  log(`[${policyName.toUpperCase()} SUMMARY]`, summary);
}

function logPolicyV2Summary(snapshot, action, result, reason) {
  const summary = buildPolicyV2Summary(snapshot, action, {
    isLegal: result !== null,
    reason,
  });
  pushPolicyDebugSummary(summary);
  if (!isFullPolicyDebugEnabled()) return;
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
    this.unmappedErrorShown = false;
    this.policyV3MappingErrorShown = false;
    this.policyV3ForceErrorShown = false;
    this.v3DecisionTurn = 0;
  }

  update(dt, game, opponent, onResult) {
    if (!this.enabled || game.dead || this.failed) return;
    this.acc += dt;
    const interval = 1000 / Math.max(0.1, this.pps);
    if (this.acc < interval) return;
    this.acc = 0;

    if (
      this.profileKind === 'cold-clear-api' ||
      this.profileKind === 'policy-v2-api' ||
      this.profileKind === 'policy-v3-api' ||
      this.profileKind === 'policy-v4-api'
    ) 
    {
      const snapshot = game.snapshot();
      this.decideRemote(snapshot, game)
        .then(action => {
          if (!action) {
            if (this.lastDecisionError === 'cold_clear_dead') game.dead = true;
            return;
          }
          if (game.dead) return;
          if (this.profileKind === 'policy-v3-api' && !isPolicyV3ReachableVerified(action)) {
            const failurePayload = buildPolicyV3FailurePayload({
              reason: 'policy_v3_unreachable_placement',
              profileKind: this.profileKind,
              snapshot,
              responseData: action?.responseData || null,
              mappedAction: action,
            });
            failurePayload.verification_reason = 'policy_v3_not_reachable_verified';
            capturePolicyV3Failure(failurePayload);
            if (!this.policyV3MappingErrorShown) {
              console.error('[POLICY V3 NOT REACHABLE VERIFIED]', failurePayload);
              this.policyV3MappingErrorShown = true;
            }
            this.failed = true;
            this.lastDecisionError = 'policy_v3_not_reachable_verified';
            return;
          }
          logAiDecision({ ai: this.profileKind, snapshot, action, source: action.source });
          const result = game.forcePlacement(action);
          if (this.profileKind === 'policy-v2-api') {
            logPolicyV2Summary(snapshot, action, result, result === null ? 'forcePlacement:null' : 'ok');
          }
          if (this.profileKind === 'policy-v3-api') {
            logPolicySummary('policy-v3', snapshot, action, result, result === null ? 'forcePlacement:null' : 'ok');
          }
          if (this.profileKind === 'policy-v4-api') {
            logPolicySummary('policy-v4', snapshot, action, result, result === null ? 'forcePlacement:null' : 'ok');
          }
          if (result === null && (this.profileKind === 'policy-v2-api' || this.profileKind === 'policy-v3-api' || this.profileKind === 'policy-v4-api')) {
            if (this.profileKind === 'policy-v2-api') {
              logPolicyV2IllegalActionDiagnostic(snapshot, action, game);
            } else if (this.profileKind === 'policy-v4-api') {
              console.error('[POLICY V4 FORCEPLACEMENT NULL]', {
                profileKind: this.profileKind,
                snapshot,
                responseData: action?.responseData || null,
                mappedAction: action,
              });
            } else {
              const failurePayload = buildPolicyV3FailurePayload({
                reason: 'policy_v3_forceplacement_null',
                profileKind: this.profileKind,
                snapshot,
                responseData: action?.responseData || null,
                mappedAction: action,
              });
              capturePolicyV3Failure(failurePayload);
              if (!this.policyV3ForceErrorShown) {
                console.error('[POLICY V3 FORCEPLACEMENT NULL]', failurePayload);
                this.policyV3ForceErrorShown = true;
              }
            }
            this.failed = true;
            this.lastDecisionError = this.profileKind === 'policy-v3-api'
              ? 'policy_v3_forceplacement_null'
              : (this.profileKind === 'policy-v4-api' ? 'policy_v4_forceplacement_null' : 'invalid_policy_move');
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
            const label = this.profileKind === 'policy-v3-api'
              ? 'Policy V3'
              : (this.profileKind === 'policy-v4-api' ? 'Policy V4' : (this.profileKind === 'policy-v2-api' ? 'Policy V2' : 'Cold Clear'));
            console.error(`[${label}] move failed. Built-in fallback is disabled for debugging:`, err);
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
      const isPolicyV3 = this.profileKind === 'policy-v3-api';
      const isPolicyV4 = this.profileKind === 'policy-v4-api';
      const kind = isPolicyV2 ? 'policy-v2' : (isPolicyV3 ? 'policy-v3' : (isPolicyV4 ? 'policy-v4' : 'cold-clear'));
      const debug = {};
      if (isPolicyV3 && isV3CaptureEnabled()) debug.v3Capture = true;
      if (isPolicyV3 && isV3DecisionCaptureEnabled()) debug.v3DecisionCapture = true;
      const response = await fetch('/api/ai/decide', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(Object.keys(debug).length ? { kind, snapshot, debug } : { kind, snapshot }),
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
        const remoteLabel = isPolicyV3 ? 'Policy V3' : (isPolicyV4 ? 'Policy V4' : 'Cold Clear');
        const reasonPrefix = isPolicyV3 ? 'policy_v3' : (isPolicyV4 ? 'policy_v4' : 'cold_clear');
        if (isPolicyV3) {
          const failurePayload = buildPolicyV3FailurePayload({
            reason: 'policy_v3_mapping_mismatch',
            profileKind: this.profileKind,
            snapshot,
            responseData: data,
            mappedAction: null,
          });
          capturePolicyV3Failure(failurePayload);
          if (!this.policyV3MappingErrorShown) {
            console.error('[POLICY V3 MAPPING MISMATCH]', failurePayload);
            this.policyV3MappingErrorShown = true;
          }
        }
        if (!this.unmappedErrorShown) {
          console.error(
            `[${remoteLabel}] unmapped placement FULL`,
            JSON.stringify(unmappedDebug, null, 2)
          );
          this.unmappedErrorShown = true;
        } else if (isFullPolicyDebugEnabled()) {
          console.debug(`[${remoteLabel}] unmapped placement suppressed duplicate`, {
            expectedCells: data?.expectedCells,
            candidateCount: unmappedDebug?.headtris?.candidateCount,
          });
        }

        this.failed = true;
        this.lastDecisionError = `${reasonPrefix}_unmapped_placement`;
        this.lastUnmappedDebug = unmappedDebug;
        return null;
      }
      if (isPolicyV3) {
        if (Array.isArray(data.capture_reasons) && data.capture_reasons.length > 0) {
          console.warn(`[V3 CAPTURE] ${data.capture_reasons.join(',')}`);
        }
        const cellsCheck = policyV3MappedCellsCheck(mapped, data);
        if (!cellsCheck.ok) {
          const failurePayload = buildPolicyV3FailurePayload({
            reason: 'policy_v3_mapping_mismatch',
            profileKind: this.profileKind,
            snapshot,
            responseData: data,
            mappedAction: mapped,
            mappedCells: cellsCheck.mappedCells,
          });
          capturePolicyV3Failure(failurePayload);
          if (!this.policyV3MappingErrorShown) {
            console.error('[POLICY V3 MAPPING MISMATCH]', failurePayload);
            this.policyV3MappingErrorShown = true;
          }
          this.failed = true;
          this.lastDecisionError = 'policy_v3_mapping_mismatch';
          return null;
        }
        if (isV3PathCaptureEnabled() || (isV3CaptureEnabled() && Array.isArray(data.capture_reasons) && data.capture_reasons.length > 0)) {
          capturePolicyV3Path(buildPolicyV3PathPayload(snapshot, data, mapped));
        }
        if (isV3DecisionCaptureEnabled() && data.decision_capture) {
          this.v3DecisionTurn += 1;
          const payload = {
            ...data.decision_capture,
            turn: data.decision_capture.turn ?? this.v3DecisionTurn,
          };
          capturePolicyV3Decision(payload);
          console.debug('[V3 DECISION CAPTURE]', payload.turn, payload.piece, payload.selected_score);
        }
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
  return found ? {
    ...found,
    piece,
    expectedCells: data.expectedCells,
    cells: data.cells,
    source: data.source || 'cold-clear',
    score: data.score,
    candidate_index: data.candidate_index,
    candidate_count: data.candidate_count,
    grounded_candidate_count: data.grounded_candidate_count,
    reachable_candidate_count: data.reachable_candidate_count,
    candidate_source: data.candidate_source,
    reachable_only: data.reachable_only,
    reachable_verified: data.reachable_verified,
    capture_reasons: data.capture_reasons,
    reachable_path: Array.isArray(data.reachable_path) ? [...data.reachable_path] : [],
    reachable_path_length: data.reachable_path_length,
    reachable_path_last_state: data.reachable_path_last_state,
    decision_capture: data.decision_capture,
    responseData: data,
  } : null;
}

function isPolicyV3ReachableVerified(action) {
  return action?.reachable_verified === true
    && action?.reachable_only === true
    && action?.candidate_source === 'reachable';
}

function policyV3MappedCellsCheck(action, data) {
  const piece = action?.piece;
  const rotation = Number(action?.rotation ?? action?.rot ?? 0);
  const x = Number(action?.x ?? 0);
  const y = Number(action?.y ?? 0);
  const mappedCells = piece ? blocks(piece, x, y, rotation) : [];
  const normalizedExpected = normalizeCells(data?.expectedCells);
  const normalizedMapped = normalizeCells(mappedCells);
  return {
    ok: !!normalizedExpected && normalizedExpected === normalizedMapped,
    mappedCells,
    normalizedExpected,
    normalizedMapped,
  };
}

function buildPolicyV3FailurePayload({
  reason,
  profileKind,
  snapshot,
  responseData = null,
  mappedAction = null,
  mappedCells = null,
}) {
  const piece = mappedAction?.piece || responseData?.piece || snapshot?.current?.piece || null;
  const rotation = Number(mappedAction?.rotation ?? responseData?.rotation ?? 0);
  const x = Number(mappedAction?.x ?? responseData?.x ?? 0);
  const y = Number(mappedAction?.y ?? responseData?.y ?? 0);
  const expectedCells = responseData?.expectedCells || mappedAction?.expectedCells || [];
  const computedMappedCells = mappedCells || (piece ? blocks(piece, x, y, rotation) : []);
  return {
    created_at: new Date().toISOString(),
    reason,
    profileKind,
    source: responseData?.source || mappedAction?.source || 'policy-v3',
    snapshot,
    responseData,
    mappedAction,
    expectedCells,
    mappedCells: computedMappedCells,
    normalizedExpected: normalizeCells(expectedCells),
    normalizedMapped: normalizeCells(computedMappedCells),
    candidate_count: responseData?.candidate_count ?? mappedAction?.candidate_count ?? null,
    grounded_candidate_count: responseData?.grounded_candidate_count ?? mappedAction?.grounded_candidate_count ?? null,
    reachable_candidate_count: responseData?.reachable_candidate_count ?? mappedAction?.reachable_candidate_count ?? null,
    candidate_source: responseData?.candidate_source ?? mappedAction?.candidate_source ?? null,
    reachable_only: responseData?.reachable_only ?? mappedAction?.reachable_only ?? null,
    reachable_verified: responseData?.reachable_verified ?? mappedAction?.reachable_verified ?? null,
    capture_reasons: responseData?.capture_reasons ?? mappedAction?.capture_reasons ?? [],
    reachable_path: responseData?.reachable_path ?? mappedAction?.reachable_path ?? [],
    reachable_path_length: responseData?.reachable_path_length ?? mappedAction?.reachable_path_length ?? null,
    reachable_path_last_state: responseData?.reachable_path_last_state ?? mappedAction?.reachable_path_last_state ?? null,
    decision_capture: responseData?.decision_capture ?? mappedAction?.decision_capture ?? null,
    current: snapshot?.current || null,
    current_piece: snapshot?.current?.piece || null,
    hold: snapshot?.hold ?? null,
    queue: Array.isArray(snapshot?.queue) ? [...snapshot.queue] : [],
    board_text: boardToText(snapshot?.board),
  };
}

function capturePolicyV3Failure(payload) {
  if (typeof window !== 'undefined') {
    window.lastPolicyV3Failure = payload;
  }
  pushPolicyDebugSummary(payload);
  fetch('/api/debug/policy_failure', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).catch(() => {});
}

function buildPolicyV3PathPayload(snapshot, responseData, mappedAction) {
  return {
    created_at: new Date().toISOString(),
    board_before: boardToText(snapshot?.board),
    current_piece: snapshot?.current?.piece || null,
    hold: snapshot?.hold ?? null,
    next: Array.isArray(snapshot?.queue) ? snapshot.queue.slice(0, 5) : [],
    selected: mappedAction ? {
      hold: !!mappedAction.hold,
      piece: mappedAction.piece,
      rotation: Number(mappedAction.rotation ?? mappedAction.rot ?? 0),
      x: Number(mappedAction.x ?? 0),
      y: Number(mappedAction.y ?? 0),
      cells: mappedAction.cells || mappedAction.expectedCells || [],
    } : null,
    expectedCells: responseData?.expectedCells || mappedAction?.expectedCells || [],
    reachable_path: Array.isArray(responseData?.reachable_path) ? responseData.reachable_path : [],
    reachable_path_length: responseData?.reachable_path_length ?? null,
    reachable_path_last_state: responseData?.reachable_path_last_state ?? null,
    candidate_count: responseData?.candidate_count ?? null,
    reachable_candidate_count: responseData?.reachable_candidate_count ?? null,
    score: responseData?.score ?? null,
    capture_reasons: responseData?.capture_reasons || [],
  };
}

function capturePolicyV3Path(payload) {
  fetch('/api/debug/policy_v3_path', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).catch(() => {});
}

function capturePolicyV3Decision(payload) {
  fetch('/api/debug/policy_v3_decision', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).catch(() => {});
}

function boardToText(board) {
  if (typeof board === 'string') return board;
  if (!Array.isArray(board)) return null;
  return board.map(row => {
    if (!Array.isArray(row)) return '';
    return row.map(cell => {
      if (cell === null || cell === false || cell === '' || cell === '.') return '.';
      if (typeof cell === 'string') return cell[0] || '.';
      return cell ? 'G' : '.';
    }).join('');
  }).join('/');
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
