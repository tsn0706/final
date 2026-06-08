import { serializeGameState } from './replayRecorder.js';

function defaultLog(message, data = null) {
  if (data) console.debug(`[SelfPlay] ${message}`, data);
  else console.debug(`[SelfPlay] ${message}`);
}

function normalizeWinner(games) {
  const [a, b] = games;
  if (a.dead && b.dead) return 'draw';
  if (a.dead) return 1;
  if (b.dead) return 0;
  return null;
}

function describeAction(action = {}) {
  const piece = action.piece || '?';
  const x = Number.isFinite(action.x) ? action.x : '?';
  const y = Number.isFinite(action.y) ? action.y : '?';
  const rot = Number.isFinite(action.rotation) ? action.rotation : '?';
  return `${piece}@x${x},y${y},r${rot}${action.hold ? ',hold' : ''}`;
}

function inferDeathReason(game, fallback = 'unknown') {
  if (!game?.dead) return null;
  if (game.reachedMatrixCeiling?.()) return 'matrix_ceiling_reached';
  if (game.isSpawnBlocked?.()) return 'spawn_blocked';
  return fallback;
}

export class SelfPlayRunner {
  constructor({
    games,
    bots,
    recorder,
    recorderFactory = null,
    maxSteps = 1000,
    autoRestart = true,
    initialDelayMs = 0,
    stepDelayMs = 0,
    playerStepDelayMs = null,
    prepareMatch = null,
    onMatchEnd = null,
    log = defaultLog,
  } = {}) {
    this.games = games || [];
    this.bots = bots || [];
    this.recorder = recorder || null;
    this.recorderFactory = recorderFactory;
    this.maxSteps = maxSteps;
    this.autoRestart = autoRestart;
    this.initialDelayMs = initialDelayMs;
    this.stepDelayMs = stepDelayMs;
    this.playerStepDelayMs = Array.isArray(playerStepDelayMs) ? playerStepDelayMs : null;
    this.prepareMatch = prepareMatch;
    this.onMatchEnd = onMatchEnd;
    this.log = log;
    this.running = false;
    this.saving = false;
    this.stepIndex = 0;
    this.frame = 0;
    this.turn = 0;
    this.timer = null;
    this.lastSaveResult = null;
  }

  start() {
    if (this.running) return;
    if (this.games.length !== 2 || this.bots.length !== 2) {
      throw new Error('SelfPlayRunner requires exactly two games and two bots.');
    }
    this.running = true;
    this.startMatch();
    this.scheduleNext();
  }

  stop() {
    this.running = false;
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
  }

  startMatch() {
    const matchMeta = this.prepareMatch?.({ games: this.games }) || null;
    for (const game of this.games) game.reset();
    for (const bot of this.bots) {
      bot.enabled = true;
      bot.profileKind = 'cold-clear-api';
      bot.acc = 0;
      bot.pendingRemote = false;
      bot.remoteErrorShown = false;
      bot.failed = false;
      bot.lastDecisionError = null;
      bot.lastUnmappedDebug = null;
    }
    this.recorder = this.recorderFactory ? this.recorderFactory(matchMeta) : this.recorder;
    if (!this.recorder) throw new Error('SelfPlayRunner requires a recorder or recorderFactory.');
    this.stepIndex = 0;
    this.frame = 0;
    this.turn = 0;
    this.saving = false;
    this.log(`match started: ${this.recorder.id}`);
  }

  scheduleNext() {
    if (!this.running || this.saving) return;
    const playerDelay = this.playerStepDelayMs
      ? this.playerStepDelayMs[this.turn % 2]
      : null;
    const delay = this.stepIndex === 0
      ? this.initialDelayMs
      : (Number.isFinite(playerDelay) ? playerDelay : this.stepDelayMs);
    this.timer = setTimeout(() => {
      this.timer = null;
      this.step().catch(err => {
        this.log('stopped after error', err);
        this.stop();
      });
    }, delay);
  }

  async step() {
    if (!this.running || this.saving) return;
    const winnerBefore = normalizeWinner(this.games);
    if (winnerBefore !== null || this.stepIndex >= this.maxSteps) {
      await this.finishMatch(winnerBefore ?? 'max_steps');
      return;
    }

    const player = this.turn % 2;
    const opponent = player === 0 ? 1 : 0;
    const self = this.games[player];
    const other = this.games[opponent];
    const bot = this.bots[player];

    if (self.dead || other.dead) {
      await this.finishMatch(normalizeWinner(this.games));
      return;
    }

    const selfBefore = serializeGameState(self);
    const opponentBefore = serializeGameState(other);
    const opponentGarbageBefore = other.pendingGarbage || 0;
    let action = null;
    try {
      action = await bot.decideRemote(self.snapshot());
    } catch (err) {
      bot.lastDecisionError = err?.message || String(err);
      throw err;
    }

    if (!action) {
      const deathReason = bot.lastDecisionError || (bot.failed ? 'cold_clear_failed' : 'cold_clear_no_action');
      const selfAfter = serializeGameState(self);
      const opponentAfter = serializeGameState(other);
      this.recorder.recordStep({
        player,
        selfBefore,
        opponentBefore,
        action: { source: 'unknown', hold: false },
        result: {
          cleared: 0,
          tspin: null,
          attack: 0,
          sent_garbage: 0,
          self_dead_after: false,
          opponent_dead_after: !!other.dead,
          death_reason: deathReason,
        },
        selfAfter,
        opponentAfter,
        frame: this.frame,
      });
      this.log(`stopped: player ${player} decision failed: ${deathReason}`, bot.lastUnmappedDebug || null);
      this.running = false;
      await this.finishMatch(`error:${deathReason}`);
      return;
    }

    const result = self.forcePlacement(action);
    let deathReason = null;
    if (!result) {
      deathReason = `invalid_force_placement:${describeAction(action)}`;
    } else if (result.attack > 0) {
      self.totalAttack = (self.totalAttack || 0) + result.attack;
      self.sendAttackTo(other, result.attack);
    }
    deathReason = deathReason || inferDeathReason(self);

    const selfAfter = serializeGameState(self);
    const opponentAfter = serializeGameState(other);
    const sentGarbage = Math.max(0, (other.pendingGarbage || 0) - opponentGarbageBefore);
    const stepResult = result || { cleared: 0, tspin: null, attack: 0 };

    this.recorder.recordStep({
      player,
      selfBefore,
      opponentBefore,
      action,
      result: {
        ...stepResult,
        sent_garbage: sentGarbage,
        self_dead_after: !!self.dead,
        opponent_dead_after: !!other.dead,
        death_reason: deathReason || inferDeathReason(other, 'opponent_dead_after_attack'),
      },
      selfAfter,
      opponentAfter,
      frame: this.frame,
    });

    if (!result) {
      this.log(`stopped: player ${player} invalid placement: ${deathReason}`);
      this.running = false;
      await this.finishMatch(`error:${deathReason}`);
      return;
    }
    if (self.dead) this.log(`player ${player} died: ${deathReason || 'unknown'} after ${describeAction(action)}`);
    if (other.dead) this.log(`player ${opponent} died: ${inferDeathReason(other, 'opponent_dead_after_attack')}`);

    this.stepIndex += 1;
    this.frame += 1;
    this.turn += 1;

    const winner = normalizeWinner(this.games);
    if (winner !== null || this.stepIndex >= this.maxSteps) {
      await this.finishMatch(winner ?? 'max_steps');
      return;
    }
    this.scheduleNext();
  }

  async finishMatch(winner) {
    if (this.saving) return;
    this.saving = true;
    this.recorder.finish({ winner });
    try {
      this.lastSaveResult = await this.recorder.save();
      this.log(`match saved: ${this.recorder.id}`, this.lastSaveResult);
      this.onMatchEnd?.({
        winner,
        games: this.games,
        recorder: this.recorder,
        saveResult: this.lastSaveResult,
      });
    } catch (err) {
      this.log('save failed', err);
      this.stop();
      throw err;
    } finally {
      this.saving = false;
    }
    if (!this.running) return;
    if (this.autoRestart) {
      this.startMatch();
      this.scheduleNext();
    } else {
      this.stop();
    }
  }
}
