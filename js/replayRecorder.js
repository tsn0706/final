export const REPLAY_FORMAT = 'headtris-replay-dataset';
export const REPLAY_VERSION = 1;

export function encodeBoard(board) {
  return (board || [])
    .map(row => (row || []).map(cell => cell || '.').join(''))
    .join('/');
}

export function serializeGameState(game) {
  return {
    board: encodeBoard(game.board),
    current: game.current?.piece ?? null,
    current_state: game.current ? {
      piece: game.current.piece,
      x: game.current.x,
      y: game.current.y,
      rot: game.current.rot,
    } : null,
    hold: game.hold ?? null,
    queue: (game.queue || []).slice(0, 14),
    combo: game.combo,
    b2b: game.b2b,
    b2b_count: game.b2bCount || 0,
    pending_garbage: game.pendingGarbage || 0,
    pending_garbage_queue: [...(game.pendingGarbageQueue || [])],
    last_attack: game.lastAttack || 0,
    pieces_placed: game.piecesPlaced || 0,
    dead: !!game.dead,
  };
}

function createId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `match_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

function localIsoString(date = new Date()) {
  const offsetMinutes = -date.getTimezoneOffset();
  const sign = offsetMinutes >= 0 ? '+' : '-';
  const abs = Math.abs(offsetMinutes);
  const pad = value => String(value).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
    + `T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
    + `${sign}${pad(Math.floor(abs / 60))}:${pad(abs % 60)}`;
}

function normalizeAction(action = {}) {
  const expectedCells = action.expectedCells || action.expected_cells || null;
  return {
    source: action.source || 'unknown',
    hold: !!action.hold,
    piece: action.piece ?? null,
    x: Number.isFinite(action.x) ? action.x : null,
    y: Number.isFinite(action.y) ? action.y : null,
    rotation: Number.isFinite(action.rotation) ? action.rotation : null,
    expectedCells,
  };
}

function tspinLabel(tspin) {
  if (!tspin) return null;
  if (typeof tspin === 'string') return tspin;
  return tspin.mini ? 'mini' : 'full';
}

function buildTraining(result = {}, action = {}) {
  const tags = [];
  if (result.tspin) tags.push('tspin');
  if ((result.cleared || 0) > 0) tags.push('clear');
  if ((result.attack || 0) > 0) tags.push('attack');
  if (action.hold) tags.push('hold');

  const reward = (result.attack || 0)
    + (result.cleared || 0) * 0.35
    + (result.tspin ? 1.25 : 0)
    - (result.self_dead_after ? 10 : 0)
    + (result.opponent_dead_after ? 10 : 0);

  return {
    usable_for_imitation: !!action && action.source !== 'unknown' && !result.self_dead_after,
    interesting: tags.length > 0,
    tags,
    reward_hint: Number(reward.toFixed(3)),
  };
}

export class ReplayRecorder {
  constructor({ gameVersion = 'v56_7', ruleset = 'headtris-tetrio-like', mode = 'coldclear-selfplay', players = [], seed = null, bagSeed = null, randomMode = null } = {}) {
    this.id = createId();
    this.startedAt = performance.now();
    this.createdAt = localIsoString();
    this.gameVersion = gameVersion;
    this.ruleset = ruleset;
    this.mode = mode;
    this.players = players;
    this.seed = seed;
    this.bagSeed = bagSeed ?? seed;
    this.randomMode = randomMode;
    this.steps = [];
    this.winner = null;
    this.saved = false;
  }

  recordStep({ player, selfBefore, opponentBefore, action, result, selfAfter, opponentAfter, frame = null, timeMs = null } = {}) {
    const cleanAction = normalizeAction(action);
    const cleanResult = {
      cleared: result?.cleared || 0,
      tspin: tspinLabel(result?.tspin),
      attack: result?.attack || 0,
      sent_garbage: result?.sent_garbage || 0,
      self_dead_after: !!result?.self_dead_after,
      opponent_dead_after: !!result?.opponent_dead_after,
      death_reason: result?.death_reason || null,
    };

    const step = {
      step: this.steps.length,
      frame: frame ?? this.steps.length,
      time_ms: timeMs ?? Math.round(performance.now() - this.startedAt),
      player,
      self_state: selfBefore,
      opponent_state: opponentBefore,
      action: cleanAction,
      result: cleanResult,
      next_self_state: selfAfter,
      next_opponent_state: opponentAfter,
      training: buildTraining(cleanResult, cleanAction),
    };
    this.steps.push(step);
    return step;
  }

  finish({ winner = null } = {}) {
    this.winner = winner;
  }

  toReplay() {
    return {
      format: REPLAY_FORMAT,
      version: REPLAY_VERSION,
      meta: {
        id: this.id,
        created_at: this.createdAt,
        game_version: this.gameVersion,
        ruleset: this.ruleset,
        mode: this.mode,
        seed: this.seed,
        bag_seed: this.bagSeed,
        random_mode: this.randomMode,
        winner: this.winner,
        steps: this.steps.length,
      },
      players: this.players,
      steps: this.steps,
    };
  }

  toDatasetSteps() {
    return this.steps.map(step => ({
      match_id: this.id,
      created_at: this.createdAt,
      seed: this.seed,
      bag_seed: this.bagSeed,
      random_mode: this.randomMode,
      step: step.step,
      frame: step.frame,
      time_ms: step.time_ms,
      player: step.player,
      self_state: step.self_state,
      opponent_state: step.opponent_state,
      action: step.action,
      result: step.result,
      next_self_state: step.next_self_state,
      next_opponent_state: step.next_opponent_state,
      training: step.training,
    }));
  }

  async save() {
    if (this.saved) return { ok: true, id: this.id, alreadySaved: true };
    const response = await fetch('/api/save_training_match', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        replay: this.toReplay(),
        dataset_steps: this.toDatasetSteps(),
      }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data.ok) throw new Error(data.error || `Save failed: HTTP ${response.status}`);
    this.saved = true;
    return data;
  }
}
