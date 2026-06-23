import { Game } from './game.js';
import { Renderer } from './render.js';
import { BotController } from './bot.js';
import { Settings } from './settings.js';
import { $ } from './dom.js';
import { playBoardFx, playTSpinReadyFx } from './fx.js';
import { GarbageMeterController } from './garbageMeter.js';
import { PlayerInputController } from './input.js';
import { ScreenController } from './screens.js';
import { SettingsPanel } from './settingsUi.js';
import { StatsPanel } from './statsPanel.js';
import { BackgroundSystem } from './backgroundSystem.js';
import { AllClearEffect } from './allClearEffect.js';
import { LobbyArena } from './lobbyArena.js';
import { ButtonFeedback } from './buttonFeedback.js';
import { MatchController } from './matchController.js';
import { DebugPanel } from './debugPanel.js';
import { MatchScoreHud } from './matchScoreHud.js';
import { MatchEndEffect } from './matchEndEffect.js';
import { AttackEnergyEffect } from './attackEnergyEffect.js';
import { RoundStartEffect } from './roundStartEffect.js';
import { PerformanceMonitor } from './performanceMonitor.js';
import { effectsCanvas } from './effectsCanvas.js';
import { ReplayRecorder } from './replayRecorder.js';
import { SelfPlayRunner } from './selfPlayRunner.js';
import { createMatchSeed, createSeededBagGenerator } from './random.js';
import { AI_PROFILES } from './aiProfiles.js';

const settings = new Settings();
const requestedSeed = getRequestedSeed();
const initialSeed = selectMatchSeed();
const player = new Game('YOU', { bagGenerator: createSeededBagGenerator(initialSeed) });
const ai = new Game('BOT', { bagGenerator: createSeededBagGenerator(initialSeed) });
const bot = new BotController();
const background = new BackgroundSystem();
const allClearEffect = new AllClearEffect();
const buttonFeedback = new ButtonFeedback({ background });
const debugPanel = new DebugPanel();
const matchEndEffect = new MatchEndEffect();
const attackEnergyEffect = new AttackEnergyEffect();
const roundStartEffect = new RoundStartEffect();
const performanceMonitor = new PerformanceMonitor({ settings });
window.headtrisSettings = settings;
window.headtrisPerformance = performanceMonitor;
window.headtrisSelfPlay = createSelfPlayControls();
applyGraphicsSettings();

const renderer = new Renderer({
  playerBoard: 'player-board',
  aiBoard: 'ai-board',
  playerHold: 'player-hold',
  aiHold: 'ai-hold',
  playerNext: 'player-next',
  aiNext: 'ai-next',
});
renderer.shadowEnabled = settings.shadowEnabled;
bot.pps = settings.aiPps;

const garbageMeters = new GarbageMeterController({
  onIncrease: (prefix) => playBoardFx(prefix, 'fx-damage'),
});

const match = new MatchController({
  player,
  ai,
  bot,
  settings,
  garbageMeters,
  background,
  allClearEffect,
  log,
  matchEndEffect,
  attackEnergyEffect,
  roundStartEffect,
  performanceMonitor,
  prepareRound: () => prepareSeededGames([player, ai], selectMatchSeed()),
});
const matchScoreHud = new MatchScoreHud({ match });

const screens = new ScreenController({
  getInLobby: () => match.state.inLobby,
  getLoadingActive: () => match.state.loadingActive,
  getPaused: () => match.state.paused,
  setFlags: (flags) => match.setFlags(flags),
});

const input = new PlayerInputController({
  player,
  settings,
  isBlocked: () => match.isInputBlocked(),
  onEscape: () => togglePauseWithBoot(),
  onLock: (result) => match.handleLock(player, ai, result),
  onTSpinReady: () => playTSpinReadyFx('player', player),
});
match.setInput(input);

const settingsPanel = new SettingsPanel({ settings, player, ai, bot, renderer, log });
settingsPanel.init();

const statsPanel = new StatsPanel({
  player,
  ai,
  settings,
  garbageMeters,
  getMatchStart: () => match.state.startTime,
  getElapsedSeconds: () => match.getElapsedSeconds(),
  getDeveloperSnapshot: () => performanceMonitor.getDebugSnapshot(),
});

debugPanel.setSnapshotProvider(() => {
  return statsPanel.getDebugSnapshot(match.getElapsedSeconds());
});

const lobbyArena = new LobbyArena({
  settings,
  onStart: (profile) => {
    match.setSelectedProfile(profile);
    startWithLoading();
  },
});
lobbyArena.init();
match.setSelectedProfile(lobbyArena.getSelectedProfile());

bindButtons();
const autoSelfPlayOptions = getAutoSelfPlayOptions();
if (autoSelfPlayOptions?.headless) {
  startHeadlessSelfPlay(autoSelfPlayOptions);
} else {
  screens.runBootSequence(() => {
    screens.showLobby();
    if (autoSelfPlayOptions) startAutoSelfPlay(autoSelfPlayOptions);
  });
  requestAnimationFrame(loop);
}
window.addEventListener('headtris:graphicsChanged', applyGraphicsSettings);
checkBackend();

function bindButtons() {
  const menuBtn = $('btn-menu');
  const exitBtn = $('btn-exit');
  const aiBtn = $('btn-ai-toggle');
  const settingsBtn = $('btn-settings-top');
  const settingsDialog = $('settings-dialog');

  setHudText(aiBtn, `AI:${bot.enabled ? 'ON' : 'OFF'}`);
  aiBtn.classList.toggle('ai-core-on', bot.enabled);
  aiBtn.classList.toggle('ai-core-off', !bot.enabled);

  menuBtn.addEventListener('click', async () => {
    await buttonFeedback.playHudPress(menuBtn);
    togglePauseWithBoot();
  });

  exitBtn.addEventListener('click', async () => {
    await buttonFeedback.playHudPress(exitBtn);
    screens.showLobby();
  });

  const toggleAiCore = async () => {
    const nextEnabled = !bot.enabled;
    await buttonFeedback.setAiCoreState(aiBtn, nextEnabled);
    bot.enabled = nextEnabled;
    setHudText(aiBtn, `AI:${bot.enabled ? 'ON' : 'OFF'}`);
  };

  aiBtn.addEventListener('click', () => toggleAiCore());

  $('btn-lobby-settings').addEventListener('click', () => settingsPanel.open());
  $('btn-debug-toggle').addEventListener('click', () => debugPanel.toggle());

  settingsBtn.addEventListener('click', async () => {
    if (settingsDialog.open) return;
    await buttonFeedback.playHudPress(settingsBtn, { hold: true });
    settingsPanel.open();
  });
  settingsDialog.addEventListener('close', () => buttonFeedback.releaseHudHold(settingsBtn));

  bindPauseMenuButtons();
  document.addEventListener('keydown', (event) => {
    if (document.getElementById('settings-dialog')?.open) return;
    if (event.repeat || event.code !== settings.keys.aiToggle) return;
    event.preventDefault();
    toggleAiCore();
  }, true);
  document.addEventListener('keydown', (event) => {
    if (event.code !== settings.keys.nextRound) return;
    if (document.getElementById('settings-dialog')?.open) return;
    if (continueRoundIfLocked()) event.preventDefault();
  }, true);

  for (const boardId of ['player-board', 'ai-board']) {
    const board = $(boardId);
    if (board) board.addEventListener('click', () => continueRoundIfLocked());
  }

  buttonFeedback.init();
}

function bindPauseMenuButtons() {
  const bindings = [
    ['btn-resume-overlay', () => screens.setPaused(false)],
    ['btn-restart-overlay', () => startWithLoading(true)],
    ['btn-settings-overlay', () => settingsPanel.open()],
    ['btn-back-lobby-overlay', () => screens.showLobby()],
  ];

  for (const [id, action] of bindings) {
    const button = $(id);
    button.addEventListener('click', async (event) => {
      await buttonFeedback.playPauseButton(event.currentTarget);
      action();
    });
  }
}

function togglePauseWithBoot() {
  screens.togglePause();
  if (screens.currentPaused()) {
    buttonFeedback.bootPauseMenu();
    focusFirstPauseButton();
  } else {
    buttonFeedback.cancelPauseBoot();
  }
}

function focusFirstPauseButton() {
  const firstPauseButton = document.querySelector('.pause-i-btn');
  if (screens.currentPaused() && firstPauseButton) buttonFeedback.setPauseSelection(firstPauseButton);
}

function setHudText(button, text) {
  if (!button) return;
  const first = Array.from(button.childNodes).find(node => node.nodeType === Node.TEXT_NODE);
  if (first) first.nodeValue = text;
  else button.insertBefore(document.createTextNode(text), button.firstChild);
}

function startWithLoading(resetSeries = true) {
  screens.runLoadingSequence(() => match.start(lobbyArena.getSelectedProfile(), { resetSeries }));
}

function continueRoundIfLocked() {
  if (window.headtrisSelfPlay?.canContinue?.()) {
    return window.headtrisSelfPlay.continueNext();
  }
  if (!match.state.roundLocked) return false;
  return match.continueToNextRound();
}

function loop(now) {
  performanceMonitor.frame(now);
  const dt = match.beginFrame(now);
  match.update(dt);
  renderer.render(player, ai, match.state);
  statsPanel.draw(now);
  matchScoreHud.update();
  performanceMonitor.measure('background', () => background.update(now));
  const fxStats = effectsCanvas.getDebugStats?.() || {};
  const bgStats = background.getDebugStats?.() || {};
  performanceMonitor.setEntities({
    bgBlocks: bgStats.bgDrawn ?? background.pieces?.length ?? 0,
    particles: (fxStats.fxAllClearParticles || 0) + (fxStats.fxTSpinParticles || 0) + (fxStats.fxAllClearCells || 0) + (fxStats.fxBolts || 0) + (fxStats.fxFlares || 0),
    trails: bgStats.bgTrails ?? 0,
    fxUpdateFps: fxStats.fxUpdateFps || 0,
    bgTargetFps: bgStats.bgTargetFps || 0,
  });
  requestAnimationFrame(loop);
}

function log(text) {
  const div = $('log');
  if (!div) return;
  const line = document.createElement('div');
  line.textContent = `[${new Date().toLocaleTimeString()}] ${text}`;
  div.prepend(line);
}


async function checkBackend() {
  const el = $('backend-status');
  if (!el) return;
  try {
    const res = await fetch('/api/health', { cache: 'no-store' });
    const data = await res.json();
    el.textContent = data.socketio ? 'Connected / Available' : 'Connected';
    el.classList.add('ok');
  } catch (err) {
    el.textContent = 'Backend: offline (use runner / app.py)';
    el.classList.add('bad');
  }
}

function applyGraphicsSettings() {
  const g = settings.graphics || {};
  document.body.classList.toggle('graphics-no-bg', !g.backgroundBlocks);
  document.body.classList.toggle('graphics-no-trails', !g.trails);
  document.body.classList.toggle('graphics-no-glow', !g.glowEffects);
  document.body.classList.toggle('graphics-no-garbage-anim', !g.garbageAnimations);
  const gameplayScale = Math.max(30, Math.min(100, Number(g.gameplayScale) || 100)) / 100;
  document.documentElement.style.setProperty('--gameplay-scale', String(gameplayScale));
  background.applyGraphics?.(g);
  attackEnergyEffect.applyGraphics?.(g);
  allClearEffect.applyGraphics?.(g);
  effectsCanvas.applyGraphics?.(g);
  performanceMonitor.paint?.(true);
}

function createSelfPlayControls() {
  let runner = null;
  let lastOptions = null;
  let lastVisible = false;
  const defaultPlayers = [
    { id: 0, name: 'Cold Clear A', type: 'cold-clear' },
    { id: 1, name: 'Cold Clear B', type: 'cold-clear' },
  ];

  const makeRecorder = (matchMeta = null) => new ReplayRecorder({
    gameVersion: 'v56_7',
    mode: matchMeta?.mode || 'coldclear-selfplay',
    players: matchMeta?.players || defaultPlayers,
    seed: matchMeta?.seed ?? null,
    bagSeed: matchMeta?.bagSeed ?? null,
    randomMode: matchMeta?.randomMode ?? null,
  });

  return {
    start(options = {}) {
      if (runner?.running || runner?.pendingStart) return runner;
      lastOptions = { ...options };
      lastVisible = false;
      const smokePlayers = buildSelfPlayPlayers(options);
      runner = buildSelfPlayRunner({
        games: [new Game(smokePlayers[0].name), new Game(smokePlayers[1].name)],
        recorderFactory: makeRecorder,
        options: {
          ...options,
          players: smokePlayers,
          botKinds: smokePlayers.map(p => p.botKind),
          replayMode: options.replayMode || 'policy-selfplay',
        },
      });
      runner.start();
      return runner;
    },
    startVisible(options = {}) {
      if (runner?.running || runner?.pendingStart) return runner;
      lastOptions = { ...options };
      lastVisible = true;
      const resetSeries = options.resetSeries !== false;
      const nextRound = options.nextRound === true;
      if (resetSeries) {
        match.state.roundNumber = 1;
        match.state.playerScore = 0;
        match.state.aiScore = 0;
      } else if (nextRound) {
        match.state.roundNumber += 1;
      }
      match.setFlags({
        paused: true,
        inLobby: false,
        loadingActive: false,
        roundLocked: false,
        roundStarting: true,
        roundEndTime: null,
        lastRoundResult: null,
        pendingScoreWinner: null,
        scoreAwarded: false,
        roundStartScanComplete: false,
        roundGo: false,
        roundStartProgress: 0,
        startTime: performance.now(),
      });
      const smokePlayers = buildSelfPlayPlayers(options);
      player.name = smokePlayers[0].name;
      ai.name = smokePlayers[1].name;
      match.setSelectedProfile({
        id: smokePlayers[1].profile?.id || smokePlayers[1].botKind,
        name: smokePlayers[1].name,
        shortName: smokePlayers[1].shortName,
      });
      $('loading-screen').classList.add('hidden');
      $('lobby-screen').classList.add('hidden');
      $('pause-overlay').classList.add('hidden');
      garbageMeters.reset();
      matchEndEffect?.clear();
      attackEnergyEffect?.clear();

      runner = buildSelfPlayRunner({
        games: [player, ai],
        recorderFactory: makeRecorder,
        options: {
          ...options,
          players: smokePlayers,
          botKinds: smokePlayers.map(p => p.botKind),
          replayMode: options.replayMode || 'policy-visible-selfplay',
          restartDelayMs: 1650,
          onMatchEnd: (event) => handleVisibleSelfPlayEnd(event),
        },
      });
      runner.pendingStart = true;
      match.beginRoundStart({
        onDone: () => {
          if (!runner?.pendingStart) return;
          runner.pendingStart = false;
          runner.start();
        },
      });
      log(`Visible selfplay started: ${smokePlayers[0].name} vs ${smokePlayers[1].name}`);
      return runner;
    },
    continueNext() {
      if (runner?.running || !lastOptions) return false;
      const nextOptions = { ...lastOptions, resetSeries: false, nextRound: true };
      if (lastVisible) this.startVisible(nextOptions);
      else this.start(nextOptions);
      return true;
    },
    stop() {
      if (runner) runner.pendingStart = false;
      runner?.stop();
      return runner;
    },
    getRunner() {
      return runner;
    },
    canContinue() {
      return !!lastOptions && !runner?.running && !runner?.pendingStart;
    },
  };
}

function handleVisibleSelfPlayEnd({ winner, recorder }) {
  const isPlayerWin = winner === 0;
  const isAiWin = winner === 1;
  const roundWinner = isPlayerWin ? 'player' : (isAiWin ? 'ai' : 'draw');
  const loserName = isPlayerWin ? (ai.name || 'Cold Clear B') : (isAiWin ? (player.name || 'Cold Clear A') : 'BOTH');

  match.setFlags({
    paused: true,
    roundLocked: true,
    roundEndTime: performance.now(),
    lastRoundResult: { winner: roundWinner, loserName },
    pendingScoreWinner: roundWinner === 'player' || roundWinner === 'ai' ? roundWinner : null,
    scoreAwarded: false,
    roundStarting: false,
    roundStartScanComplete: false,
    roundGo: false,
    roundStartProgress: 1,
  });

  if (roundWinner === 'player' || roundWinner === 'ai') {
    matchEndEffect?.play({
      winner: roundWinner,
      loser: roundWinner === 'player' ? 'ai' : 'player',
      onScoreImpact: () => match.awardPendingScore({ flash: false }),
    });
  } else {
    log(`Visible selfplay stopped without death: ${String(winner)} / ${recorder?.id || 'no-replay'}`);
  }
}

function buildSelfPlayPlayers(options = {}) {
  const botKinds = Array.isArray(options.botKinds) && options.botKinds.length
    ? options.botKinds
    : ['cold-clear-api', 'cold-clear-api'];
  return botKinds.slice(0, 2).map((botKind, index) => {
    const profile = findProfileByBotKind(botKind);
    const name = profile?.name || (botKind === 'cold-clear-api' ? 'Cold Clear' : botKind);
    return {
      id: index,
      name: `${name} ${index === 0 ? 'A' : 'B'}`,
      shortName: profile?.shortName || profile?.portrait || name,
      type: botKind.replace(/-api$/, ''),
      botKind,
      profile,
    };
  });
}

function findProfileByBotKind(botKind) {
  return AI_PROFILES.find(profile => profile.botKind === botKind) || null;
}

function buildSelfPlayRunner({ games, recorderFactory, options = {} }) {
  const botA = new BotController();
  const botB = new BotController();
  const playerPps = Array.isArray(options.playerPps) ? options.playerPps : null;
  if (playerPps) {
    if (Number.isFinite(playerPps[0]) && playerPps[0] > 0) botA.pps = playerPps[0];
    if (Number.isFinite(playerPps[1]) && playerPps[1] > 0) botB.pps = playerPps[1];
  }
  const playerStepDelayMs = playerPps
    ? playerPps.map(pps => Number.isFinite(pps) && pps > 0 ? 1000 / pps : null)
    : (options.playerStepDelayMs ?? null);
  return new SelfPlayRunner({
    games,
    bots: [botA, botB],
    botKinds: options.botKinds ?? null,
    recorderFactory,
    maxSteps: options.maxSteps ?? 1000,
    autoRestart: options.headless ? options.autoRestart !== false : (options.autoRestart !== false || settings.autoStart),
    initialDelayMs: options.initialDelayMs ?? 0,
    stepDelayMs: options.stepDelayMs ?? 0,
    playerStepDelayMs,
    speedMultiplier: options.speedMultiplier ?? 1,
    restartDelayMs: options.restartDelayMs ?? 0,
    saveMatches: options.saveMatches !== false,
    prepareMatch: () => ({
      ...prepareSeededGames(games, selectMatchSeed({ seed: options.seed, workerIndex: options.workerIndex })),
      players: options.players ?? null,
      mode: options.replayMode ?? null,
    }),
    onMatchEnd: options.onMatchEnd ?? null,
    log: options.log ?? ((message, data) => {
      console.debug(`[SelfPlay] ${message}`, data || '');
      log(`SelfPlay ${message}`);
    }),
  });
}

function getAutoSelfPlayOptions() {
  const params = new URLSearchParams(window.location.search);
  const p1 = params.get('p1') || params.get('p0');
  const p2 = params.get('p2') || params.get('p1Bot');
  const requestedBotKinds = [p1, p2].map(normalizeBotKind);
  const hasBotQuery = requestedBotKinds.some(Boolean);
  if (params.get('selfplay') !== '1' && !hasBotQuery) return null;
  const maxSteps = Number(params.get('maxSteps'));
  const stepDelayMs = Number(params.get('stepDelayMs'));
  const initialDelayMs = Number(params.get('initialDelayMs'));
  const p0DelayMs = Number(params.get('p0DelayMs'));
  const p1DelayMs = Number(params.get('p1DelayMs'));
  const speedMultiplier = Number(params.get('speedMultiplier'));
  const workers = Number(params.get('workers'));
  const seed = params.get('seed');
  const saveMatches = resolveSaveMatches(params);
  const debugAiMoves = params.get('debugAiMoves') === '1';
  if (debugAiMoves) {
    window.headtris = window.headtris || {};
    window.headtris.debug = window.headtris.debug || {};
    window.headtris.debug.aiMoves = true;
  }
  const playerStepDelayMs = [
    Number.isFinite(p0DelayMs) && p0DelayMs >= 0 ? p0DelayMs : null,
    Number.isFinite(p1DelayMs) && p1DelayMs >= 0 ? p1DelayMs : null,
  ];
  const speed = resolveSelfPlaySpeed(params, {
    visible: params.get('visible') === '1' || (hasBotQuery && params.get('visible') !== '0'),
    hasBotQuery,
    settings,
  });
  if (speed.playerPps) {
    console.info('[SELFPLAY SPEED]', {
      p1Pps: speed.playerPps[0],
      p2Pps: speed.playerPps[1],
      source: speed.source,
    });
  }
  return {
    visible: params.get('visible') === '1' || (hasBotQuery && params.get('visible') !== '0'),
    headless: params.get('visible') === '0',
    maxSteps: Number.isFinite(maxSteps) && maxSteps > 0 ? maxSteps : 1000,
    stepDelayMs: 0,
    initialDelayMs: Number.isFinite(initialDelayMs) && initialDelayMs >= 0 ? initialDelayMs : 0,
    playerStepDelayMs: playerStepDelayMs.some(value => value !== null) ? playerStepDelayMs : null,
    playerPps: speed.playerPps,
    autoRestart: params.get('autoRestart') !== '0',
    speedMultiplier: Number.isFinite(speedMultiplier) && speedMultiplier > 0 ? Math.max(1, Math.min(1000, Math.floor(speedMultiplier))) : 1,
    workers: Number.isFinite(workers) && workers > 0 ? Math.max(1, Math.min(32, Math.floor(workers))) : 1,
    seed: seed && seed.trim() ? seed.trim() : null,
    saveMatches,
    botKinds: [
      requestedBotKinds[0] || 'cold-clear-api',
      requestedBotKinds[1] || 'cold-clear-api',
    ],
    replayMode: hasBotQuery ? 'policy-visible-smoke' : 'coldclear-selfplay',
  };
}

function resolveSelfPlaySpeed(params, { visible, hasBotQuery, settings }) {
  const pps = parsePositiveNumber(params.get('pps'));
  const p1Pps = parsePositiveNumber(params.get('p1Pps') ?? params.get('p0Pps'));
  const p2Pps = parsePositiveNumber(params.get('p2Pps'));
  const stepDelayMs = parsePositiveNumber(params.get('stepDelayMs'));
  const defaultPps = visible || hasBotQuery ? 2 : Number(settings?.aiPps);

  let source = 'settings/default';
  let basePps = Number.isFinite(defaultPps) && defaultPps > 0 ? defaultPps : 1.5;
  if (stepDelayMs !== null) {
    basePps = 1000 / stepDelayMs;
    source = 'stepDelayMs';
  }
  if (pps !== null) {
    basePps = pps;
    source = 'pps';
  }

  const resolved = [
    p1Pps !== null ? p1Pps : basePps,
    p2Pps !== null ? p2Pps : basePps,
  ];
  if (p1Pps !== null || p2Pps !== null) source = 'p1Pps/p2Pps';
  return {
    playerPps: resolved,
    source,
  };
}

function parsePositiveNumber(value) {
  if (value === null || value === undefined || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : null;
}

function normalizeBotKind(value) {
  const raw = value && value.trim() ? value.trim() : null;
  if (!raw) return null;
  if (AI_PROFILES.some(profile => profile.botKind === raw)) return raw;
  const profile = AI_PROFILES.find(item => item.id === raw);
  return profile?.botKind || null;
}

function resolveSaveMatches(params) {
  const values = [
    params.get('saveMatches'),
    params.get('saveDataset'),
    params.get('saveReplay'),
  ].filter(value => value !== null);
  if (!values.length) return true;
  const last = String(values[values.length - 1]).trim().toLowerCase();
  return !['0', 'false', 'no', 'off'].includes(last);
}

function startAutoSelfPlay(options) {
  const start = options.visible
    ? window.headtrisSelfPlay.startVisible
    : window.headtrisSelfPlay.start;
  start({
    maxSteps: options.maxSteps,
    stepDelayMs: options.stepDelayMs,
    initialDelayMs: options.initialDelayMs,
    playerStepDelayMs: options.playerStepDelayMs,
    playerPps: options.playerPps,
    autoRestart: options.autoRestart,
    speedMultiplier: options.speedMultiplier,
    seed: options.seed,
    saveMatches: options.saveMatches,
    botKinds: options.botKinds,
    replayMode: options.replayMode,
  });
}

function startHeadlessSelfPlay(options) {
  document.body.classList.add('headless-selfplay');
  $('loading-screen')?.classList.add('hidden');
  $('lobby-screen')?.classList.add('hidden');
  $('pause-overlay')?.classList.add('hidden');
  match.setFlags({
    paused: true,
    inLobby: false,
    loadingActive: false,
    roundLocked: false,
    roundStarting: false,
  });

  const workerCount = options.workers ?? 1;
  const runners = [];
  console.log('[SelfPlay Headless] started', {
    workers: workerCount,
    maxSteps: options.maxSteps,
    autoRestart: options.autoRestart,
    speedMultiplier: options.speedMultiplier,
  });

  for (let workerIndex = 0; workerIndex < workerCount; workerIndex += 1) {
    const players = [
      { id: 0, name: `Cold Clear A W${workerIndex}`, type: 'cold-clear' },
      { id: 1, name: `Cold Clear B W${workerIndex}`, type: 'cold-clear' },
    ];
    const recorderFactory = (matchMeta = null) => new ReplayRecorder({
      gameVersion: 'v56_7',
      mode: 'coldclear-headless-selfplay',
      players,
      seed: matchMeta?.seed ?? null,
      bagSeed: matchMeta?.bagSeed ?? null,
      randomMode: matchMeta?.randomMode ?? null,
    });
    const runner = buildSelfPlayRunner({
      games: [new Game(players[0].name), new Game(players[1].name)],
      recorderFactory,
      options: {
        ...options,
        workerIndex,
        log: createHeadlessSelfPlayLog(workerIndex),
        onMatchEnd: ({ winner, recorder, saveResult, saveError }) => {
          console.log('[SelfPlay Headless] match complete', {
            worker: workerIndex,
            winner,
            id: recorder?.id,
          });
          if (saveResult) {
            console.log('[SelfPlay Headless] saved replay/dataset', {
              worker: workerIndex,
              id: saveResult.id,
              replay: saveResult.replay_path,
              dataset: saveResult.dataset_path,
              steps: saveResult.steps,
            });
          } else if (saveError) {
            console.error('[SelfPlay Headless] save failed', { worker: workerIndex, error: saveError });
          }
        },
      },
    });
    runners.push(runner);
    console.log(`[SelfPlay Worker ${workerIndex}] started`);
    runner.start();
  }

  window.headtrisHeadlessSelfPlay = {
    runners,
    stop() {
      for (const runner of runners) runner.stop();
    },
  };
}

function createHeadlessSelfPlayLog(workerIndex) {
  return (message, data) => {
    console.debug(`[SelfPlay Worker ${workerIndex}] ${message}`, data || '');
    if (String(message).includes('[SelfPlay Restart] started')) {
      console.log('[SelfPlay Headless] restarted', { worker: workerIndex });
    }
  };
}

function getRequestedSeed() {
  const seed = new URLSearchParams(window.location.search).get('seed');
  return seed && seed.trim() ? seed.trim() : null;
}

function selectMatchSeed({ seed = null, workerIndex = null } = {}) {
  const baseSeed = seed || requestedSeed || createMatchSeed();
  return workerIndex === null || workerIndex === undefined
    ? baseSeed
    : `${baseSeed}:worker:${workerIndex}`;
}

function prepareSeededGames(games, seed) {
  const bagSeed = String(seed);
  for (const game of games) {
    game.setBagGenerator(createSeededBagGenerator(bagSeed));
  }
  return {
    seed: bagSeed,
    bagSeed,
    randomMode: 'shared-seeded-7bag',
  };
}
