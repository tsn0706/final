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
    speedMultiplier = 1,
    restartDelayMs = 0,
    prepareMatch = null,
    onMatchEnd = null,
    log = defaultLog,
    botKinds = null,
    saveMatches = true,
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
    this.speedMultiplier = Math.max(1, Math.min(1000, Math.floor(Number(speedMultiplier) || 1)));
    this.restartDelayMs = Math.max(0, Number(restartDelayMs) || 0);
    this.prepareMatch = prepareMatch;
    this.onMatchEnd = onMatchEnd;
    this.log = log;
    this.botKinds = Array.isArray(botKinds) ? botKinds : null;
    this.saveMatches = saveMatches !== false;
    this.state = 'idle';
    this.running = false;
    this.saving = false;
    this.stepIndex = 0;
    this.frame = 0;
    this.turn = 0;
    this.timer = null;
    this.restartTimer = null;
    this.lastSaveResult = null;
    this.virtualTimeMs = 0;
    this.playerNextStepAt = [0, 0];
  }

  setState(next) {
    if (this.state === next) return;
    this.log(`[SelfPlay State] ${this.state} -> ${next}`);
    this.state = next;
  }

  start() {
    if (this.state === 'running' || this.state === 'finishing' || this.state === 'restarting') return;
    if (this.games.length !== 2 || this.bots.length !== 2) {
      throw new Error('SelfPlayRunner requires exactly two games and two bots.');
    }
    this.startMatch();
    this.scheduleNext();
  }

  stop() {
    this.setState('stopped');
    this.running = false;
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    if (this.restartTimer) clearTimeout(this.restartTimer);
    this.restartTimer = null;
    this.stopDecisions();
  }

  startMatch() {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    if (this.restartTimer) clearTimeout(this.restartTimer);
    this.restartTimer = null;
    const matchMeta = this.prepareMatch?.({ games: this.games }) || null;
    for (const game of this.games) game.reset();
    for (const [index, bot] of this.bots.entries()) {
      bot.enabled = true;
      bot.profileKind = this.botKinds?.[index] || bot.profileKind || 'cold-clear-api';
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
    this.virtualTimeMs = 0;
    this.playerNextStepAt = [0, 0];
    this.saving = false;
    this.running = true;
    this.setState('running');
    this.log(`match started: ${this.recorder.id}`);
  }

  stopDecisions() {
    for (const bot of this.bots) {
      bot.acc = 0;
      bot.pendingRemote = false;
    }
  }

  scheduleNext() {
    if (this.state !== 'running' || !this.running || this.saving) return;
    const delay = this.nextScheduleDelay();
    this.timer = setTimeout(() => {
      this.timer = null;
      this.runStepBatch().catch(err => {
        this.log('stopped after error', err);
        this.stop();
      });
    }, delay);
  }

  nextScheduleDelay() {
    if (this.stepIndex === 0) return this.initialDelayMs;
    if (!this.playerStepDelayMs) return this.stepDelayMs;

    const nextAt = Math.min(...this.playerNextStepAt);
    return Math.max(0, nextAt - this.virtualTimeMs);
  }

  selectStepPlayer() {
    if (!this.playerStepDelayMs) return this.turn % 2;

    const active = [0, 1].filter(index => !this.games[index]?.dead);
    if (!active.length) return this.turn % 2;
    let bestTime = Math.min(...active.map(index => this.playerNextStepAt[index]));
    const tied = active.filter(index => this.playerNextStepAt[index] === bestTime);
    const preferred = this.turn % 2;
    const player = tied.includes(preferred) ? preferred : tied[0];
    this.virtualTimeMs = Math.max(this.virtualTimeMs, this.playerNextStepAt[player]);
    return player;
  }

  advancePlayerSchedule(player) {
    if (!this.playerStepDelayMs) return;
    const interval = this.playerStepDelayMs[player];
    const fallback = this.stepDelayMs > 0 ? this.stepDelayMs : 1000;
    const nextInterval = Number.isFinite(interval) && interval > 0 ? interval : fallback;
    this.playerNextStepAt[player] = this.virtualTimeMs + Math.max(0, nextInterval);
  }

  async runStepBatch() {
    const steps = this.speedMultiplier;
    for (let i = 0; i < steps; i += 1) {
      if (this.state !== 'running' || !this.running || this.saving) return;
      await this.step({ scheduleNext: false });
    }
    this.scheduleNext();
  }

  async step({ scheduleNext = true } = {}) {
    if (this.state !== 'running' || !this.running || this.saving) return;
    const winnerBefore = normalizeWinner(this.games);
    if (winnerBefore !== null || this.stepIndex >= this.maxSteps) {
      await this.finishMatch(winnerBefore ?? 'max_steps');
      return;
    }

    const player = this.selectStepPlayer();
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
      if (deathReason === 'cold_clear_dead') {
        self.dead = true;
      }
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
          self_dead_after: !!self.dead,
          opponent_dead_after: !!other.dead,
          death_reason: deathReason,
        },
        selfAfter,
        opponentAfter,
        frame: this.frame,
      });
      if (deathReason === 'cold_clear_dead') {
        this.log(`player ${player} died: cold_clear_dead`);
        await this.finishMatch(normalizeWinner(this.games));
        return;
      }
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
    this.advancePlayerSchedule(player);

    const winner = normalizeWinner(this.games);
    if (winner !== null || this.stepIndex >= this.maxSteps) {
      await this.finishMatch(winner ?? 'max_steps');
      return;
    }
    if (scheduleNext) this.scheduleNext();
  }

  async finishMatch(winner) {
    if (this.state === 'finishing' || this.state === 'restarting' || this.state === 'waiting_continue') return;
    this.setState('finishing');
    this.running = false;
    this.saving = true;
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.stopDecisions();
    this.recorder.finish({ winner });
    let saveResult = null;
    let saveError = null;
    if (this.saveMatches) {
      try {
        saveResult = await this.recorder.save();
        this.lastSaveResult = saveResult;
        this.log(`match saved: ${this.recorder.id}`, saveResult);
      } catch (err) {
        saveError = err;
        this.log('save failed', err);
      } finally {
        this.saving = false;
      }
    } else {
      saveResult = { ok: true, skipped: true, reason: 'save_disabled', id: this.recorder.id };
      this.lastSaveResult = saveResult;
      this.log(`match save skipped: ${this.recorder.id}`, saveResult);
      this.saving = false;
    }
    this.onMatchEnd?.({
      winner,
      games: this.games,
      recorder: this.recorder,
      saveResult,
      saveError,
    });
    if (this.autoRestart) {
      this.setState('restarting');
      this.log('[SelfPlay Restart] scheduled');
      this.restartTimer = setTimeout(() => {
        this.restartTimer = null;
        if (this.state !== 'restarting') return;
        this.log('[SelfPlay Restart] started');
        this.startMatch();
        this.scheduleNext();
      }, this.restartDelayMs);
    } else {
      this.setState('waiting_continue');
    }
  }
}
