import { $ } from './dom.js';
import { playBoardFx } from './fx.js';
import { configureBotForProfile } from './botFactory.js';

export class MatchController {
  constructor({ player, ai, bot, settings, garbageMeters, background, allClearEffect, matchEndEffect = null, attackEnergyEffect = null, roundStartEffect = null, performanceMonitor = null, prepareRound = null, log = () => {} }) {
    this.player = player;
    this.ai = ai;
    this.bot = bot;
    this.settings = settings;
    this.garbageMeters = garbageMeters;
    this.background = background;
    this.allClearEffect = allClearEffect;
    this.matchEndEffect = matchEndEffect;
    this.attackEnergyEffect = attackEnergyEffect;
    this.roundStartEffect = roundStartEffect;
    this.performanceMonitor = performanceMonitor;
    this.prepareRound = prepareRound;
    this.log = log;
    this.input = null;
    this.autoNextTimer = null;

    this.state = {
      paused: true,
      inLobby: true,
      loadingActive: true,
      lastFrame: performance.now(),
      gravityAcc: 0,
      softAcc: 0,
      startTime: performance.now(),
      selectedProfile: null,
      roundNumber: 1,
      playerScore: 0,
      aiScore: 0,
      roundLocked: false,
      roundStarting: true,
      roundStartScanComplete: false,
      roundGo: false,
      roundStartProgress: 0,
      roundEndTime: null,
      lastRoundResult: null,
      pendingScoreWinner: null,
      scoreAwarded: false,
      seedMeta: null,
      roundStarting: false,
      roundStartScanComplete: false,
      roundGo: false,
      roundStartProgress: 1,
    };
  }

  setInput(input) {
    this.input = input;
  }

  setFlags(flags) {
    Object.assign(this.state, flags);
  }

  setSelectedProfile(profile) {
    this.state.selectedProfile = profile;
  }

  getSelectedProfile() {
    return this.state.selectedProfile;
  }

  isInputBlocked() {
    return this.state.paused || this.state.inLobby || this.state.loadingActive || this.state.roundLocked || this.state.roundStarting;
  }

  getElapsedSeconds() {
    const end = this.state.roundEndTime || performance.now();
    return Math.max(1, (end - this.state.startTime) / 1000);
  }

  beginRoundStart({ onDone = null } = {}) {
    this.state.roundStarting = true;
    this.state.roundStartScanComplete = false;
    this.state.roundGo = false;
    this.state.roundStartProgress = 0;
    this.roundStartEffect?.play({
      onProgress: (progress) => {
        this.state.roundStartProgress = progress;
      },
      onScanComplete: () => {
        this.state.roundStartScanComplete = true;
        this.state.roundGo = true;
        this.state.roundStartProgress = 1;
        this.state.startTime = performance.now();
      },
      onDone: () => {
        this.state.roundStarting = false;
        this.state.roundGo = false;
        this.state.roundStartProgress = 1;
        this.state.startTime = performance.now();
        onDone?.();
      },
    });
  }

  start(profile, options = {}) {
    this.clearAutoNextTimer();
    const selectedProfile = profile || this.state.selectedProfile;
    const resetSeries = options.resetSeries !== false;
    const nextRound = options.nextRound === true;
    this.state.selectedProfile = selectedProfile;

    if (resetSeries) {
      this.state.roundNumber = 1;
      this.state.playerScore = 0;
      this.state.aiScore = 0;
    } else if (nextRound) {
      this.state.roundNumber += 1;
    }

    this.player.name = 'YOU';
    this.ai.name = selectedProfile?.name || 'BOT';
    this.state.seedMeta = this.prepareRound?.({ player: this.player, ai: this.ai, selectedProfile, resetSeries, nextRound }) || null;
    this.player.reset();
    this.ai.reset();
    this.matchEndEffect?.clear();
    this.attackEnergyEffect?.clear();
    this.roundStartEffect?.clear();
    this.garbageMeters.reset();
    this.player.lockDelayMs = this.settings.lockDelayMs;
    this.ai.lockDelayMs = this.settings.lockDelayMs;

    this.setFlags({
      paused: false,
      inLobby: false,
      loadingActive: false,
      roundLocked: false,
      roundStarting: true,
      roundStartScanComplete: false,
      roundGo: false,
      roundStartProgress: 0,
      roundEndTime: null,
      lastRoundResult: null,
      pendingScoreWinner: null,
      scoreAwarded: false,
      roundStarting: false,
      roundStartScanComplete: false,
      roundGo: false,
      roundStartProgress: 1,
      gravityAcc: 0,
      softAcc: 0,
      startTime: performance.now(),
    });

    $('lobby-screen').classList.add('hidden');
    $('pause-overlay').classList.add('hidden');

    configureBotForProfile(this.bot, selectedProfile, this.settings);
    this.input?.reset();
    this.beginRoundStart();
    this.log(`${resetSeries ? 'Match start' : 'Next round'}: ${this.ai.name} / Round ${String(this.state.roundNumber).padStart(2, '0')}`);
  }

  continueToNextRound() {
    if (!this.state.roundLocked || this.state.inLobby || this.state.loadingActive) return false;
    this.clearAutoNextTimer();
    this.awardPendingScore({ flash: true });
    this.matchEndEffect?.clear();
    this.start(this.state.selectedProfile, { resetSeries: false, nextRound: true });
    return true;
  }

  concludeRound() {
    if (this.state.roundLocked) return;
    const playerDead = !!this.player.dead;
    const aiDead = !!this.ai.dead;
    let winner = 'draw';
    let loserName = 'BOTH';

    if (playerDead && !aiDead) {
      winner = 'ai';
      loserName = 'YOU';
    } else if (aiDead && !playerDead) {
      winner = 'player';
      loserName = this.ai.name || 'AI';
    }

    this.setFlags({
      paused: true,
      roundLocked: true,
      roundEndTime: performance.now(),
      lastRoundResult: { winner, loserName },
      pendingScoreWinner: (winner === 'player' || winner === 'ai') ? winner : null,
      scoreAwarded: false,
      roundStarting: false,
      roundStartScanComplete: false,
      roundGo: false,
      roundStartProgress: 1,
    });
    if (winner === 'player' || winner === 'ai') {
      this.matchEndEffect?.play({
        winner: winner === 'player' ? 'player' : 'ai',
        loser: winner === 'player' ? 'ai' : 'player',
        onScoreImpact: () => this.awardPendingScore({ flash: false }),
      });
    }
    this.scheduleAutoNextRound();
    this.log(`Round ${String(this.state.roundNumber).padStart(2, '0')} COMPLETE: ${loserName}`);
  }

  clearAutoNextTimer() {
    if (!this.autoNextTimer) return;
    clearTimeout(this.autoNextTimer);
    this.autoNextTimer = null;
  }

  scheduleAutoNextRound() {
    this.clearAutoNextTimer();
    if (!this.settings.autoStart) return;
    this.autoNextTimer = setTimeout(() => {
      this.autoNextTimer = null;
      this.continueToNextRound();
    }, 1650);
  }


  awardPendingScore({ flash = false } = {}) {
    const winner = this.state.pendingScoreWinner;
    if (!winner || this.state.scoreAwarded) return false;
    if (winner === 'player') this.state.playerScore += 1;
    if (winner === 'ai') this.state.aiScore += 1;
    this.state.scoreAwarded = true;
    this.state.pendingScoreWinner = null;
    return true;
  }

  update(dt) {
    if (this.state.paused || this.state.inLobby || this.state.loadingActive || this.state.roundStarting) return;

    this.input?.updateHorizontal(dt);
    this.updatePlayerGravity(dt);

    if (!this.ai.dead) this.ai.updateSpawnAutoDrop(dt);
    this.bot.update(dt, this.ai, this.player, (source, target, result) => this.handleLock(source, target, result));

    if (this.player.dead || this.ai.dead) {
      this.concludeRound();
    }
  }

  updatePlayerGravity(dt) {
    if (this.player.dead) return;
    this.player.updateSpawnAutoDrop(dt);
    this.state.gravityAcc += dt;
    this.state.softAcc += dt;

    if (this.input?.softDropping) this.updateSoftDrop(dt);

    if (this.state.gravityAcc >= this.settings.gravityMs) {
      this.state.gravityAcc = 0;
      const result = this.player.tickGravity();
      if (result) this.handleLock(this.player, this.ai, result);
    }

    if (!this.input?.softDropping) {
      const lockResult = this.player.updateLockDelay(dt);
      if (lockResult) this.handleLock(this.player, this.ai, lockResult);
    }
  }

  updateSoftDrop(dt) {
    if (this.settings.sdf === Infinity) {
      let moved = false;
      while (this.player.move(0, -1, false)) moved = true;
      this.state.softAcc = 0;
      if (moved) this.player.resetLockDelayIfGrounded();
      const result = this.player.updateLockDelay(dt);
      if (result) this.handleLock(this.player, this.ai, result);
      return;
    }

    const softInterval = Math.max(1, this.settings.gravityMs / Math.max(1, this.settings.sdf));
    while (this.state.softAcc >= softInterval) {
      this.state.softAcc -= softInterval;
      const moved = this.player.move(0, -1, false);
      if (!moved) break;
    }
    const result = this.player.updateLockDelay(dt);
    if (result) this.handleLock(this.player, this.ai, result);
  }

  handleLock(source, target, result) {
    const sourcePrefix = source === this.player ? 'player' : 'ai';
    const targetPrefix = target === this.player ? 'player' : 'ai';

    if (result.cleared > 0) playBoardFx(sourcePrefix, 'fx-clear');

    if (result.attack > 0) {
      const perf = { lines: result.attack, total: 0, logic: 0, boardFx: 0, background: 0, energy: 0, garbage: 0 };
      const t0 = performance.now();
      source.totalAttack = (source.totalAttack || 0) + result.attack;
      const tLogic = performance.now();
      source.sendAttackTo(target, result.attack);
      perf.logic = performance.now() - tLogic;
      const tBoard = performance.now();
      playBoardFx(sourcePrefix, 'fx-attack');
      playBoardFx(targetPrefix, 'fx-damage');
      perf.boardFx = performance.now() - tBoard;
      const tBg = performance.now();
      this.background.reactToAttack(result.attack);
      perf.background = performance.now() - tBg;
      const tEnergy = performance.now();
      this.attackEnergyEffect?.play({ source: sourcePrefix, target: targetPrefix, attack: result.attack });
      perf.energy = performance.now() - tEnergy;
      perf.total = performance.now() - t0;
      this.performanceMonitor?.recordAttack(perf);
      const spinLabel = result.tspin ? (result.tspin.mini ? ' (T-Spin Mini)' : ' (T-Spin)') : '';
      this.log(`${source.name} attacked ${result.attack} lines${spinLabel}`);
    }

    if (result.cleared > 0) {
      this.background.reactToCombo(source.combo);
      this.background.reactToB2B(source.b2bCount || 0);
      if (source.isAllClear && source.isAllClear()) {
        this.background.reactToPerfectClear();
        this.allClearEffect.trigger(`${sourcePrefix}-board`);
      }
    }
  }

  beginFrame(now) {
    const dt = Math.min(50, now - this.state.lastFrame);
    this.state.lastFrame = now;
    return dt;
  }
}
